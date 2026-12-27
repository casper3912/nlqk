"""download_simlex999 against a fake server. Nothing here uses the network."""

import io
import zipfile

import pytest
import requests

import nlqk
from nlqk.corpus import download_simlex999 as dl

REAL_GET, REAL_REQUEST = requests.get, requests.Session.request  # before conftest blocks them
HEAD = "word1\tword2\tPOS\tSimLex999"
ROWS = [
    "old\tnew\tA\t1.58",
    "wife\thusband\tN\t2.3",
    "book\ttext\tN\t6.35",
    "book\twife\tN\t0.1",
    "go\tcome\tV\t2.42",
]


def make_zip(rows=ROWS, name="SimLex-999/SimLex-999.txt", text=None):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, text if text is not None else "\n".join([HEAD, *rows]) + "\n")
    return b.getvalue()


class Resp:
    def __init__(self, body=b"", status=200):
        self.body, self.status, self.chunks = body, status, []

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.exceptions.HTTPError(str(self.status))

    def iter_content(self, chunk_size):
        self.chunks.append(chunk_size)
        for i in range(0, len(self.body), chunk_size):
            yield self.body[i : i + chunk_size]


@pytest.fixture
def serve(monkeypatch):
    calls = []

    def set_(resp):
        def get(url, **k):
            calls.append((url, k))
            if isinstance(resp, Exception):
                raise resp
            return resp

        monkeypatch.setattr(requests, "get", get)
        return calls

    return set_


@pytest.fixture
def root():
    return nlqk.get_data_folder() / "corpora"


def test_success(serve, root):
    calls = serve(Resp(make_zip()))
    assert dl() is True
    assert calls == [("https://fh295.github.io/SimLex-999.zip", {"stream": True, "timeout": 30})]
    d = root / "SimLex-999"
    assert zipfile.is_zipfile(root / "SimLex-999.zip")
    assert (d / "nouns.txt").read_text(encoding="utf-8").splitlines() == [
        "book",
        "husband",
        "text",
        "wife",
    ]
    assert (d / "nouns_data.txt").read_text(encoding="utf-8").splitlines() == [HEAD, *ROWS[1:4]]


def test_large_download_is_chunked(serve, root):
    rows = [f"w{i}\tx{i}\tN\t{i}.5" for i in range(9000)]
    r = Resp(make_zip(rows))
    serve(r)
    assert dl() is True and r.chunks == [8192]
    assert len((root / "SimLex-999" / "nouns.txt").read_text().splitlines()) == 18000


def test_no_nouns(serve, root):
    serve(Resp(make_zip(ROWS[:1])))
    assert dl() is True
    assert (root / "SimLex-999" / "nouns.txt").read_text() == ""


def test_unicode_words(serve, root):
    serve(Resp(make_zip(["café\tnaïve\tN\t1.0"])))
    assert dl() is True
    assert (root / "SimLex-999" / "nouns.txt").read_text(encoding="utf-8").splitlines() == [
        "café",
        "naïve",
    ]


def test_second_call_uses_cache(serve):
    calls = serve(Resp(make_zip()))
    assert dl() and dl() is True and len(calls) == 1


@pytest.mark.parametrize("status", [400, 403, 404, 500, 503])
def test_http_error(status, serve, root, capsys):
    serve(Resp(status=status))
    assert dl() is False
    assert (
        capsys.readouterr().out == f"Error downloading file: {status}\n"
        and not (root / "SimLex-999.zip").exists()
    )


@pytest.mark.parametrize(
    "exc",
    [
        requests.exceptions.ConnectionError("x"),
        requests.exceptions.Timeout("x"),
        requests.exceptions.SSLError("x"),
    ],
)
def test_connection_errors(exc, serve, capsys):
    serve(exc)
    assert dl() is False and "Error downloading file: x" in capsys.readouterr().out


def test_archive_without_the_file(serve, capsys):
    serve(Resp(make_zip(name="other.txt")))
    assert dl() is False
    assert "SimLex-999 file not found" in capsys.readouterr().out


def test_unreadable_output_folder(serve, monkeypatch, capsys):
    import builtins

    serve(Resp(make_zip()))
    real = builtins.open

    def bad(f, *a, **k):
        if str(f).endswith("SimLex-999.txt") and k.get("mode") == "r":
            raise IOError("denied")
        return real(f, *a, **k)

    monkeypatch.setattr(builtins, "open", bad)
    assert dl() is False
    assert capsys.readouterr().out == "Error accessing file: denied\n"


def test_missing_pos_column_raises(serve):
    serve(Resp(make_zip(text="word1\tword2\na\tb\n")))
    with pytest.raises(KeyError, match="POS"):
        dl()


def test_corrupt_download_fails_then_recovers(serve, root, capsys):
    calls = serve(Resp(b"<html>not a zip</html>"))
    assert dl() is False
    assert "Error unpacking file" in capsys.readouterr().out
    assert not (root / "SimLex-999.zip").exists()
    serve(Resp(make_zip()))
    assert dl() is True and len(calls) == 2
    assert (root / "SimLex-999" / "nouns.txt").exists()


def test_damaged_zip_contents_fail_then_recover(serve, root):
    body = make_zip()
    start = body.index(b"wife")
    serve(Resp(body[:start] + b"WIFE" + body[start + 4 :]))  # checksum no longer matches
    assert dl() is False and not (root / "SimLex-999.zip").exists()
    serve(Resp(make_zip()))
    assert dl() is True


def test_corrupt_leftover_zip_is_replaced(serve, root):
    root.mkdir(parents=True)
    (root / "SimLex-999.zip").write_bytes(b"half a downl")
    calls = serve(Resp(make_zip()))
    assert dl() is True and len(calls) == 1


def test_archive_without_the_file_keeps_failing(serve):
    serve(Resp(make_zip(name="other.txt")))
    assert dl() is False and dl() is False


def test_existing_zip_is_extracted_without_downloading(root):
    root.mkdir(parents=True)
    (root / "SimLex-999.zip").write_bytes(make_zip())
    assert dl() is True and (root / "SimLex-999" / "nouns.txt").exists()


def test_silent_server_does_not_hang(monkeypatch, root, capsys):
    """A real local socket that accepts the connection and then never answers."""
    import socket

    with socket.create_server(("127.0.0.1", 0)) as s:
        monkeypatch.setattr(
            nlqk.defaults, "SIMLEX_999_URL", f"http://127.0.0.1:{s.getsockname()[1]}/x.zip"
        )
        monkeypatch.setattr(nlqk.defaults, "DOWNLOAD_TIMEOUT", 0.2)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setattr(requests, "get", REAL_GET)
        monkeypatch.setattr(requests.Session, "request", REAL_REQUEST)
        assert dl() is False
    assert "timed out" in capsys.readouterr().out
    assert not (root / "SimLex-999.zip").exists()
