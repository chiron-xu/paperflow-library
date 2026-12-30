import hashlib
from datetime import UTC, datetime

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
