"""Path-style SigV4 S3 requests for general-purpose compatible buckets."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import quote, urlsplit

import httpx
from lxml import etree

from scripts.common import WireError, required_env
from scripts.retry import HTTP_BACKOFF, retry_after_seconds, wait_before_retry


class S3Error(WireError):
    pass


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    last_modified: datetime


def _encode(value: str, *, path: bool = False) -> str:
    return quote(value, safe="/-_.~" if path else "-_.~")


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.digest(key, message.encode(), "sha256")


def _xml(raw: bytes, expected: str) -> etree._Element:
    try:
        root = etree.fromstring(raw, parser=etree.XMLParser(resolve_entities=False, no_network=True))
        if etree.QName(root).localname == expected and not root.getroottree().docinfo.doctype:
            return root
    except (etree.XMLSyntaxError, ValueError):
        pass
    raise S3Error(f"S3 returned an invalid {expected} response")


class S3Client:
    def __init__(self, http: httpx.Client, endpoint: str, region: str, access_key: str,
                 secret_key: str, session_token: str | None = None) -> None:
        url = urlsplit(endpoint.rstrip("/"))
        if url.scheme not in {"https", "http"} or not url.hostname or url.username or url.query or url.fragment:
            raise S3Error("Invalid S3 endpoint")
        if url.path and any(part in {"", ".", ".."} for part in url.path[1:].split("/")):
            raise S3Error("Invalid S3 endpoint path")
        self.http, self.endpoint, self.host = http, f"{url.scheme}://{url.netloc}", url.netloc
        self.base_path, self.region = url.path, region
        self.access_key, self.secret_key, self.session_token = access_key, secret_key, session_token

    @classmethod
    def from_env(cls, http: httpx.Client, prefix: str = "S3") -> S3Client:
        return cls(http, required_env("S3_ENDPOINT"), required_env("S3_REGION"),
                   required_env(f"{prefix}_ACCESS_KEY_ID"), required_env(f"{prefix}_SECRET_ACCESS_KEY"),
                   os.getenv(f"{prefix}_SESSION_TOKEN"))

    def _request(self, method: str, bucket: str, key: str = "", *, payload: bytes = b"",
                 headers: Mapping[str, str] | None = None, query: Mapping[str, str] | None = None,
                 allow_missing: bool = False, now: datetime | None = None,
                 verify: Callable[[httpx.Response], None] | None = None) -> httpx.Response:
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket)
            or ".." in bucket
            or any(part in {".", ".."} for part in key.split("/"))
        ):
            raise S3Error("Invalid S3 object path")
        path = _encode(f"{self.base_path}/{bucket}" + (f"/{key}" if key else ""), path=True)
        query_string = "&".join(f"{k}={v}" for k, v in sorted(
            (_encode(k), _encode(v)) for k, v in (query or {}).items()
        ))
        digest = hashlib.sha256(payload).hexdigest()
        signed = {k.lower(): " ".join(v.split()) for k, v in (headers or {}).items()}
        signed.update({"host": self.host, "x-amz-content-sha256": digest})
        if self.session_token:
            signed["x-amz-security-token"] = self.session_token
        url = self.endpoint + path + (f"?{query_string}" if query_string else "")

        for delay in (*HTTP_BACKOFF, None):
            retry_after = 0
            response = None
            try:
                timestamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
                request_headers = self._sign(method, path, query_string, signed | {"x-amz-date": timestamp})
                request = self.http.build_request(method, url, headers=request_headers, content=payload)
                response = self.http.send(request, follow_redirects=False, stream=verify is not None)
                if response.is_success or (allow_missing and response.status_code == 404):
                    if verify is not None:
                        with closing(response):
                            verify(response)
                    return response
                response.close()
                message = f"S3 {method} returned HTTP {response.status_code}"
                if response.status_code != 429 and response.status_code < 500:
                    raise S3Error(message)
                retry_after = retry_after_seconds(response.headers.get("retry-after"))
            except httpx.RequestError:
                message = f"S3 {method} request failed" if response is None else "S3 source integrity read failed"
            if delay is None or not wait_before_retry(delay, retry_after):
                raise S3Error(message) from None

    def _sign(self, method: str, path: str, query_string: str, signed: dict[str, str]) -> dict[str, str]:
        timestamp, digest = signed["x-amz-date"], signed["x-amz-content-sha256"]
        names = ";".join(sorted(signed))
        canonical_headers = "".join(f"{k}:{signed[k]}\n" for k in sorted(signed))
        canonical_request = "\n".join((method, path, query_string, canonical_headers, names, digest))
        scope = f"{timestamp[:8]}/{self.region}/s3/aws4_request"
        to_sign = "\n".join(("AWS4-HMAC-SHA256", timestamp, scope, hashlib.sha256(canonical_request.encode()).hexdigest()))
        signing_key = b"AWS4" + self.secret_key.encode()
        for part in scope.split("/"):
            signing_key = _hmac(signing_key, part)
        signature = _hmac(signing_key, to_sign).hex()
        signed["authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{scope}, SignedHeaders={names}, Signature={signature}"
        )
        return signed

    def head_object(self, bucket: str, key: str) -> httpx.Headers | None:
        response = self._request("HEAD", bucket, key, headers={"accept-encoding": "identity"}, allow_missing=True)
        return None if response.status_code == 404 else response.headers

    def get_object(self, bucket: str, key: str, *, byte_range: str | None = None,
                   allow_missing: bool = False) -> httpx.Response:
        if byte_range and not byte_range.startswith("bytes="):
            raise S3Error("S3 range must use bytes")
        return self._request("GET", bucket, key, headers={"range": byte_range} if byte_range else None,
                             allow_missing=allow_missing)

    def put_object(self, bucket: str, key: str, body: bytes, *, content_type: str,
                   cache_control: str | None = None) -> None:
        headers = {"content-type": content_type}
        if cache_control:
            headers["cache-control"] = cache_control
        self._request("PUT", bucket, key, payload=body, headers=headers)

    def verified_etag(self, bucket: str, key: str, *, size: int, sha256: str) -> str:
        # S3-compatible providers do not consistently expose an uploaded SHA-256 via HEAD.
        def verify(response: httpx.Response) -> None:
            length, digest = 0, hashlib.sha256()
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise S3Error("S3 verification requires an unencoded source object")
            for chunk in response.iter_bytes():
                length += len(chunk)
                if length > size:
                    raise S3Error("S3 source exceeds its declared size")
                digest.update(chunk)
            if length != size or digest.hexdigest() != sha256 or not response.headers.get("etag"):
                raise S3Error("S3 source checksum, size, or ETag verification failed")

        response = self._request("GET", bucket, key, headers={"accept-encoding": "identity"}, verify=verify)
        return response.headers["etag"]

    def copy_object(self, source_bucket: str, source_key: str, bucket: str, key: str, *,
                    content_type: str, cache_control: str, sha256: str, source_etag: str | None = None) -> None:
        headers = {
            "x-amz-copy-source": _encode(f"/{source_bucket}/{source_key}", path=True),
            "x-amz-metadata-directive": "REPLACE",
            "x-amz-meta-sha256": sha256,
            "content-type": content_type,
            "cache-control": cache_control,
        }
        if source_etag is not None:
            headers["x-amz-copy-source-if-match"] = source_etag
        response = self._request("PUT", bucket, key, headers=headers)
        _xml(response.content, "CopyObjectResult")

    def delete_object(self, bucket: str, key: str) -> None:
        self._request("DELETE", bucket, key, allow_missing=True)

    def list_objects_v2(self, bucket: str, *, prefix: str = "") -> Iterator[ObjectInfo]:
        query = {"list-type": "2", "prefix": prefix}
        seen = set()
        while True:
            root = _xml(self._request("GET", bucket, query=query).content, "ListBucketResult")
            for item in root.findall("{*}Contents"):
                try:
                    key = item.findtext("{*}Key")
                    size = int(item.findtext("{*}Size", ""))
                    modified = datetime.fromisoformat(item.findtext("{*}LastModified", ""))
                    if not key or not key.startswith(prefix) or size < 0 or modified.tzinfo is None:
                        raise ValueError
                except ValueError:
                    raise S3Error("Invalid S3 list entry") from None
                yield ObjectInfo(key, size, modified)
            if root.findtext("{*}IsTruncated") != "true":
                return
            token = root.findtext("{*}NextContinuationToken")
            if not token or token in seen:
                raise S3Error("Invalid S3 continuation token")
            seen.add(token)
            query["continuation-token"] = token
