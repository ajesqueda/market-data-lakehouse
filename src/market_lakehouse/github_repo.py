"""Just enough of the GitHub REST API for the paper-portfolio repo: files, branches, PRs.

The token should be fine-grained and limited to that one private repo (Contents and
Pull requests: read and write). It is sent only in the Authorization header.
"""

from __future__ import annotations

import base64

import requests

API = "https://api.github.com"


class Repo:
    def __init__(self, full_name: str, token: str, session: requests.Session | None = None,
                 timeout: float = 30.0) -> None:
        if not token:
            raise ValueError("PAPER_GITHUB_TOKEN is required")
        self.name = full_name
        self.http = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json",
                        "X-GitHub-Api-Version": "2022-11-28"}
        self.timeout = timeout

    def _call(self, method: str, path: str, ok_404: bool = False, **kw):
        resp = self.http.request(method, f"{API}/repos/{self.name}{path}",
                                 headers=self.headers, timeout=self.timeout, **kw)
        if ok_404 and resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise RuntimeError(f"GitHub {method} {path}: HTTP {resp.status_code} "
                               f"{resp.text[:300]}")
        return resp.json() if resp.text else None

    def default_branch(self) -> str:
        return self._call("GET", "")["default_branch"]

    def read(self, path: str, ref: str | None = None) -> str | None:
        data = self._call("GET", f"/contents/{path}", ok_404=True,
                          params={"ref": ref} if ref else None)
        return None if data is None else base64.b64decode(data["content"]).decode()

    def write(self, path: str, text: str, message: str, branch: str) -> None:
        current = self._call("GET", f"/contents/{path}", ok_404=True, params={"ref": branch})
        body = {"message": message, "branch": branch,
                "content": base64.b64encode(text.encode()).decode()}
        if current:
            body["sha"] = current["sha"]
        self._call("PUT", f"/contents/{path}", json=body)

    def branch_from(self, new: str, base: str) -> None:
        sha = self._call("GET", f"/git/ref/heads/{base}")["object"]["sha"]
        self._call("POST", "/git/refs", json={"ref": f"refs/heads/{new}", "sha": sha})

    def open_pr(self, head: str, base: str, title: str, body: str) -> dict:
        return self._call("POST", "/pulls", json={"head": head, "base": base,
                                                  "title": title, "body": body})

    def pulls(self, state: str = "closed", per_page: int = 30) -> list[dict]:
        return self._call("GET", "/pulls", params={"state": state, "per_page": per_page,
                                                   "sort": "updated", "direction": "desc"})
