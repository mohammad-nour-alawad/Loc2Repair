from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests

GITHUB_RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
GITHUB_MAX_RETRIES = 6
GITHUB_BACKOFF_BASE_S = 1.0
GITHUB_BACKOFF_MAX_S = 30.0


def _retry_sleep_seconds(response: Optional[requests.Response], attempt: int) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after and retry_after.isdigit():
            return max(0.0, float(retry_after))

        reset_epoch = response.headers.get("X-RateLimit-Reset")
        if reset_epoch and reset_epoch.isdigit():
            delay = float(int(reset_epoch) - int(time.time()))
            if delay > 0:
                # Add one second buffer for clock skew.
                return delay + 1.0

    backoff = min(GITHUB_BACKOFF_BASE_S * (2 ** max(0, attempt - 1)), GITHUB_BACKOFF_MAX_S)
    return max(0.0, backoff)


def gh_request(
    method: str,
    url: str,
    headers: Dict[str, str],
    *,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 60,
    allow_404: bool = False,
) -> requests.Response:
    last_exc: Optional[BaseException] = None
    for attempt in range(1, GITHUB_MAX_RETRIES + 1):
        response: Optional[requests.Response] = None
        try:
            response = requests.request(method, url, headers=headers, params=params, timeout=timeout)
            if allow_404 and response.status_code == 404:
                return response
            if response.status_code in GITHUB_RETRY_STATUS_CODES:
                if attempt >= GITHUB_MAX_RETRIES:
                    response.raise_for_status()
                sleep_s = _retry_sleep_seconds(response, attempt)
                print(
                    f"[retry] {response.status_code} {url} attempt={attempt}/{GITHUB_MAX_RETRIES} "
                    f"sleep={sleep_s:.1f}s"
                )
                if sleep_s > 0:
                    time.sleep(sleep_s)
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            status_code = response.status_code if response is not None else None
            if status_code is not None and status_code not in GITHUB_RETRY_STATUS_CODES:
                raise
            if attempt >= GITHUB_MAX_RETRIES:
                raise
            sleep_s = _retry_sleep_seconds(response, attempt)
            print(
                f"[retry] request_error url={url} attempt={attempt}/{GITHUB_MAX_RETRIES} "
                f"sleep={sleep_s:.1f}s err={exc}"
            )
            if sleep_s > 0:
                time.sleep(sleep_s)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"request failed without error details: {url}")


def get_github_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "swe-bench-adapter",
    }


def check_github_auth(token: str) -> None:
    headers = get_github_headers(token)
    r = gh_request("GET", "https://api.github.com/rate_limit", headers, timeout=30)
    data = r.json()
    core = data.get("resources", {}).get("core", {})
    print("[GitHub] Auth OK.")
    print(f"[GitHub] rate_limit core: remaining={core.get('remaining')} / limit={core.get('limit')}")


def gh_get_json(url: str, headers: Dict[str, str], params: Optional[Dict[str, Any]] = None) -> Any:
    r = gh_request("GET", url, headers, params=params, timeout=60)
    return r.json()


def gh_get_bytes(url: str, headers: Dict[str, str], params: Optional[Dict[str, Any]] = None) -> bytes:
    r = gh_request("GET", url, headers, params=params, timeout=120)
    return r.content


def fetch_pull_request(owner: str, repo: str, pr_number: int, headers: Dict[str, str]) -> Dict[str, Any]:
    return gh_get_json(f"https://api.github.com/repos/{owner}/{repo}/pulls/{pr_number}", headers)


def fetch_issue_comments(owner: str, repo: str, issue_number: int, headers: Dict[str, str]) -> List[Dict[str, Any]]:
    return gh_get_json(
        f"https://api.github.com/repos/{owner}/{repo}/issues/{issue_number}/comments",
        headers,
        params={"per_page": 100},
    )


def fetch_commit(owner: str, repo: str, sha: str, headers: Dict[str, str]) -> Dict[str, Any]:
    return gh_get_json(f"https://api.github.com/repos/{owner}/{repo}/commits/{sha}", headers)


def pr_exists(owner: str, repo: str, pr_number: int, headers: Dict[str, str]) -> bool:
    url = f"https://api.github.com/repos/{owner}/{repo}/pulls/{pr_number}"
    r = gh_request("GET", url, headers, timeout=30, allow_404=True)
    if r.status_code == 404:
        return False
    return True


def fetch_issue(owner: str, repo: str, issue_number: int, headers: Dict[str, str]) -> Optional[Dict[str, Any]]:
    url = f"https://api.github.com/repos/{owner}/{repo}/issues/{issue_number}"
    r = gh_request("GET", url, headers, timeout=60, allow_404=True)
    if r.status_code == 404:
        return None
    return r.json()
