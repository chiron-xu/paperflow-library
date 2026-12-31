import hashlib
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from scripts.s3_client import S3Client, S3Error

URL = "https://s3.example"


def test_aws_published_sigv4_get_range_vector(respx_mock):
    route = respx_mock.get("https://examplebucket.s3.amazonaws.com/test.txt").respond(206)
    with httpx.Client() as http:
        s3 = S3Client(http, "https://examplebucket.s3.amazonaws.com", "us-east-1", "AKIAIOSFODNN7EXAMPLE",
                      "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
        s3._request("GET", "test.txt", headers={"range": "bytes=0-9"}, now=datetime(2013, 5, 24, tzinfo=UTC))
    auth = route.calls.last.request.headers["authorization"]
    assert auth.endswith("Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41")
    assert "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date" in auth


def test_path_encoding_content_types_session_token_and_cross_bucket_copy(respx_mock):
    read = respx_mock.get(URL + "/staging/a%20b/%E4%B8%AD%2B.png").respond(206)
    copy = respx_mock.put(URL + "/public/published/plot.png").respond(
        200, text="<CopyObjectResult><ETag>digest</ETag></CopyObjectResult>"
    )
    body = b"sample object"
    put = respx_mock.put(URL + "/public/index.json").respond(200)
    head = respx_mock.head(URL + "/public/index.json").respond(404)
    remove = respx_mock.delete(URL + "/public/index.json").respond(204)
    with httpx.Client() as http:
        s3 = S3Client(http, URL, "test-1", "id", "key", "test-token")
        s3.get_object("staging", "a b/中+.png", byte_range="bytes=0-4095")
        s3.copy_object("staging", "a b/中+.png", "public", "published/plot.png",
                       content_type="image/png", cache_control="immutable", sha256="a" * 64, source_etag='"source"')
        s3.put_object("public", "index.json", body, content_type="application/json")
        assert s3.head_object("public", "index.json") is None
        s3.delete_object("public", "index.json")
    assert read.calls.last.request.headers["range"] == "bytes=0-4095"
    assert read.calls.last.request.headers["x-amz-security-token"] == "test-token"
    assert copy.calls.last.request.headers["x-amz-copy-source"] == "/staging/a%20b/%E4%B8%AD%2B.png"
    assert copy.calls.last.request.headers["x-amz-copy-source-if-match"] == '"source"'
    assert copy.calls.last.request.headers["x-amz-metadata-directive"] == "REPLACE"
    assert put.calls.last.request.headers["x-amz-content-sha256"] == hashlib.sha256(body).hexdigest()
    assert head.called and remove.called


def test_s3_copy_rejects_error_even_with_200(respx_mock):
    respx_mock.put(URL + "/public/object").respond(200, text="<Error><Code>InternalError</Code></Error>")
    with httpx.Client() as http, pytest.raises(S3Error, match="CopyObjectResult"):
        s3 = S3Client(http, URL, "test-1", "id", "key")
        s3.copy_object("staging", "object", "public", "object", content_type="application/json",
                       cache_control="immutable", sha256="a" * 64)


def test_s3_listing_paginates_and_encodes_query(respx_mock):
    def page(request):
        token = request.url.params.get("continuation-token")
        truncated = "<IsTruncated>true</IsTruncated><NextContinuationToken>p/+ =</NextContinuationToken>" if not token else ""
        name = "first" if not token else "second"
        return httpx.Response(200, text=f"""
           <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
             {truncated}<Contents><Key>path/{name}</Key><Size>8</Size>
             <LastModified>2026-12-29T10:00:00.000Z</LastModified></Contents>
           </ListBucketResult>""")

    route = respx_mock.get(URL + "/public").mock(side_effect=page)
    with httpx.Client() as http:
        rows = list(S3Client(http, URL, "test-1", "id", "key").list_objects_v2("public", prefix="path/"))
    assert [row.key for row in rows] == ["path/first", "path/second"]
    assert route.calls.last.request.url.query == b"continuation-token=p%2F%2B%20%3D&list-type=2&prefix=path%2F"


def test_s3_verification_requires_exact_payload_and_pins_etag(respx_mock):
    body = b"example paper"
    respx_mock.get(URL + "/bucket/object").respond(200, content=body, headers={"ETag": '"fixed"'})
    with httpx.Client() as http:
        storage = S3Client(http, URL, "test-1", "id", "key")
        assert storage.verified_etag("bucket", "object", size=len(body), sha256=hashlib.sha256(body).hexdigest()) == '"fixed"'
        with pytest.raises(S3Error, match="checksum"):
            storage.verified_etag("bucket", "object", size=len(body), sha256="a" * 64)


@pytest.mark.parametrize("fixed_time", [False, True])
def test_s3_retry_signing_uses_attempt_time_unless_explicit(respx_mock, retry_sleeps, monkeypatch, fixed_time):
    start = datetime(2026, 12, 31, 23, 59, 50, tzinfo=UTC)
    times = [start + timedelta(seconds=seconds) for seconds in (0, 5, 25, 55)]
    clock = iter(times)

    class Clock:
        @staticmethod
        def now(tz):
            assert tz == UTC and not fixed_time
            return next(clock)

    monkeypatch.setattr("scripts.s3_client.datetime", Clock)
    route = respx_mock.put(URL + "/bucket/object").mock(side_effect=[
        httpx.WriteError("temporary"),
        httpx.Response(429, headers={"Retry-After": "20"}),
        httpx.Response(524),
        httpx.Response(200),
    ])
    with httpx.Client() as http:
        storage = S3Client(http, URL, "test-1", "id", "key")
        storage._request("PUT", "bucket", "object", payload=b"paper", now=start if fixed_time else None)
    assert retry_sleeps == [5, 20, 30]
    assert [call.request.headers["x-amz-date"] for call in route.calls] == [
        date.strftime("%Y%m%dT%H%M%SZ") for date in ([start] * 4 if fixed_time else times)
    ]
    assert len({call.request.headers["authorization"] for call in route.calls}) == (1 if fixed_time else 4)
    assert all(call.request.content == b"paper" for call in route.calls)


class SourceStream(httpx.SyncByteStream):
    def __init__(self, data=b"", *, interrupted=False):
        self.data = data
        self.interrupted = interrupted
        self.closed = False

    def __iter__(self):
        yield self.data
        if self.interrupted:
            raise httpx.ReadError("temporary")

    def close(self):
        self.closed = True


def test_s3_verified_etag_retries_midstream_and_closes_responses(monkeypatch, retry_sleeps):
    body = b"example paper"
    headers = {"ETag": '"verified"'}
    streams = [SourceStream(), SourceStream(body[:5], interrupted=True), SourceStream(), SourceStream(body)]
    responses = [
        httpx.Response(502, stream=streams[0]),
        httpx.Response(200, headers=headers, stream=streams[1]),
        httpx.Response(504, headers={"Retry-After": "40"}, stream=streams[2]),
        httpx.Response(200, headers=headers, stream=streams[3]),
    ]
    requests = []

    def respond(request):
        requests.append(request)
        return responses[len(requests) - 1]

    def sleep(seconds):
        assert all(stream.closed for stream in streams[:len(requests)])
        retry_sleeps.append(seconds)

    monkeypatch.setattr("scripts.retry.sleep", sleep)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        storage = S3Client(http, URL, "test-1", "id", "key")
        assert storage.verified_etag("bucket", "object", size=len(body), sha256=hashlib.sha256(body).hexdigest()) == '"verified"'
    assert len(requests) == 4 and retry_sleeps == [5, 15, 40]
    assert all(stream.closed for stream in streams)
    assert all(request.headers["accept-encoding"] == "identity" for request in requests)


@pytest.mark.parametrize(("body", "headers", "error"), [
    (b"pape", {"ETag": '"source"'}, "checksum, size, or ETag"),
    (b"paper!", {"ETag": '"source"'}, "declared size"),
    (b"other", {"ETag": '"source"'}, "checksum, size, or ETag"),
    (b"paper", {}, "checksum, size, or ETag"),
    (b"paper", {"ETag": '"source"', "Content-Encoding": "gzip"}, "unencoded source"),
])
def test_s3_verified_etag_does_not_retry_integrity_failures(body, headers, error, retry_sleeps):
    stream = SourceStream(body)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, stream=stream, headers=headers)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http, pytest.raises(S3Error, match=error):
        S3Client(http, URL, "test-1", "id", "key").verified_etag(
            "bucket", "object", size=5, sha256=hashlib.sha256(b"paper").hexdigest(),
        )
    assert len(requests) == 1 and retry_sleeps == [] and stream.closed
