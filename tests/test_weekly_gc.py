from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from scripts.s3_client import ObjectInfo
from scripts.weekly_gc import collect

NOW = datetime(2026, 12, 30, tzinfo=UTC)
SLUG = "arxiv_2501.12948"
ACTIVE = "a" * 12
RETIRED = "b" * 12
RECENT = "c" * 12
EXACT = "d" * 12


def object_info(rev, age, name="bundle.json"):
    return ObjectInfo(f"published/{SLUG}/{rev}/{name}", 1, NOW - timedelta(days=age))


@pytest.mark.parametrize("dry_run", [False, True])
def test_revision_gc_retains_active_recent_and_exactly_seven_day_objects(dry_run):
    storage = Mock()
    retired = object_info(RETIRED, 8)
    storage.list_objects_v2.return_value = [
        object_info(ACTIVE, 30), retired, object_info(RECENT, 10), object_info(RECENT, 6, "origin.pdf"),
        object_info(EXACT, 7), ObjectInfo("published/catalog.json", 1, NOW - timedelta(days=10)),
        ObjectInfo("published/unrelated/object", 1, NOW - timedelta(days=10)),
    ]
    assert_main = Mock()
    assert collect(storage, "public", {(SLUG, ACTIVE)}, now=NOW, dry_run=dry_run, assert_main=assert_main) == [retired.key]
    if dry_run:
        storage.delete_object.assert_not_called()
        assert_main.assert_not_called()
    else:
        storage.delete_object.assert_called_once_with("public", retired.key)
        assert_main.assert_called_once()
