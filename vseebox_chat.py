"""Watch on vSeeBox support bot for Chatwoot.

Chatwoot sends incoming website-chat messages to POST /vseebox/webhook. The
bot fetches the conversation history, asks an OpenCode Go model (OpenAI-
compatible chat completions) to answer with tools backed by the site's public
read-only API, sends the reply back through the Chatwoot API, and hands the
conversation to a human when needed.

Environment:
  VSEEBOX_CHATWOOT_ACCOUNT_ID   Chatwoot account for Watch on vSeeBox (required)
  VSEEBOX_CHATWOOT_BOT_TOKEN    AgentBot access token used to post replies
  CHATWOOT_USER_TOKEN           Human/admin token used to read history and hand off
  VSEEBOX_WEBHOOK_SECRET        Shared secret appended to the AgentBot webhook URL
  VSEEBOX_HANDOFF_AGENT_ID      Chatwoot user id to assign on handoff (optional)
  VSEEBOX_LLM_API_KEY           OpenCode Go API key (also reads OPENCODE_API_KEY)
  VSEEBOX_LLM_BASE_URL          Default: https://opencode.ai/inference/go/openai/v1
  VSEEBOX_LLM_MODEL             Default: deepseek-v4.1-flash
  VSEEBOX_API_BASE              Site base URL (default: https://watchonvseebox.com)
  VSEEBOX_GITHUB_DOCS_TOKEN     Read-only GitHub token for the help docs folder
  VSEEBOX_DOCS_LOCAL_REPO       Local sparse checkout of movie-catalog (preferred
                                on the server; no GitHub API token needed)
  VSEEBOX_GITHUB_DOCS_REPO      Default: zebfross/movie-catalog
  VSEEBOX_GITHUB_DOCS_PATH      Default: docs/chatbot
  VSEEBOX_GITHUB_DOCS_REF       Default: main
  VSEEBOX_GITHUB_DOCS_TTL       Cache seconds for docs (default: 300)
  VSEEBOX_CHAT_BOT_SECRET       Shared secret for the site's account API
"""

import base64
import html
import json
import logging
import os
import re
import subprocess
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests
from flask import Blueprint, jsonify, request

vseebox_bp = Blueprint("vseebox", __name__)

DEFAULT_API_BASE = "https://watchonvseebox.com"
DEFAULT_LLM_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_DOCS_REPO = "zebfross/movie-catalog"
DEFAULT_DOCS_PATH = "docs/chatbot"
DEFAULT_DOCS_REF = "main"
DEFAULT_DOCS_TTL = 300
MAX_DOC_CHARS = 12000
DOC_EXTENSIONS = (".md", ".markdown", ".txt")
FALLBACK_REPLY = (
    "I'm having trouble answering that right now. I've flagged the chat for a "
    "human, so someone can follow up here."
)
HANDOFF_LABEL = "needs-human"
MAX_HISTORY_MESSAGES = 30
MAX_TOOL_ROUNDS = 6

ET = ZoneInfo("America/New_York")

_seen_lock = threading.Lock()
_seen_messages = OrderedDict()
_conversation_locks = {}
_conversation_locks_guard = threading.Lock()
_docs_lock = threading.Lock()
_docs_cache = {"key": None, "expires": 0.0, "files": None}


def _env(name, default=""):
    return (os.environ.get(name) or default).strip()


def _api_base():
    return _env("VSEEBOX_API_BASE", DEFAULT_API_BASE).rstrip("/")


def _account_id():
    try:
        return int(_env("VSEEBOX_CHATWOOT_ACCOUNT_ID", "0"))
    except ValueError:
        return 0


def _chatwoot_url():
    return _env("CHATWOOT_URL", "https://chat.inceptify.com").rstrip("/")


def _user_token():
    return _env("VSEEBOX_CHATWOOT_USER_TOKEN") or _env("CHATWOOT_USER_TOKEN")


def _bot_token():
    return _env("VSEEBOX_CHATWOOT_BOT_TOKEN")


def _llm_base_url():
    return _env("VSEEBOX_LLM_BASE_URL", DEFAULT_LLM_BASE_URL).rstrip("/")


def _llm_api_key():
    return _env("VSEEBOX_LLM_API_KEY") or _env("OPENCODE_API_KEY")


def _chat_bot_secret():
    return _env("VSEEBOX_CHAT_BOT_SECRET") or _env("CHAT_BOT_SECRET")


def _model():
    return _env("VSEEBOX_LLM_MODEL", DEFAULT_MODEL)


def _docs_token():
    return _env("VSEEBOX_GITHUB_DOCS_TOKEN") or _env("GITHUB_DOCS_TOKEN")


def _docs_local_repo():
    return _env("VSEEBOX_DOCS_LOCAL_REPO")


def _docs_repo():
    return _env("VSEEBOX_GITHUB_DOCS_REPO", DEFAULT_DOCS_REPO)


def _docs_path():
    return _env("VSEEBOX_GITHUB_DOCS_PATH", DEFAULT_DOCS_PATH).strip("/")


def _docs_ref():
    return _env("VSEEBOX_GITHUB_DOCS_REF", DEFAULT_DOCS_REF)


def _docs_ttl():
    try:
        return max(0, int(_env("VSEEBOX_GITHUB_DOCS_TTL", str(DEFAULT_DOCS_TTL))))
    except ValueError:
        return DEFAULT_DOCS_TTL


def _site_get(path, params=None, timeout=15):
    url = _api_base() + path
    headers = {"User-Agent": "WatchOnVSeeBoxChat/1.0"}
    resp = requests.get(url, params=params or {}, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _strip_html(value):
    text = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _fmt_when(iso_value):
    """ISO timestamp -> {'utc': ..., 'et': 'Thu Jan 1, 8:00 PM ET'}."""
    if not iso_value:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        et = dt.astimezone(ET)
        hour = et.strftime("%I").lstrip("0") or "12"
        et_text = f"{et.strftime('%a %b')} {et.day}, {hour}:{et.strftime('%M %p')} ET"
        utc_text = dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        return {"et": et_text, "utc": utc_text}
    except (TypeError, ValueError):
        return {"utc": str(iso_value)}


def _score_text(scores):
    scores = scores or {}
    parts = []
    if scores.get("imdb") is not None:
        parts.append(f"IMDb {scores['imdb']}")
    if scores.get("rotten_tomatoes") is not None:
        parts.append(f"RT {scores['rotten_tomatoes']}%")
    if scores.get("metacritic") is not None:
        parts.append(f"Metacritic {scores['metacritic']}")
    return ", ".join(parts)


def _title_summary(t):
    return {
        "title": t.get("title"),
        "type": t.get("type"),
        "slug": t.get("slug"),
        "year": t.get("year"),
        "genres": t.get("genres") or [],
        "runtime_minutes": t.get("runtime_minutes"),
        "quality": t.get("quality"),
        "scores": _score_text(t.get("scores")),
        "page": (t.get("links") or {}).get("page"),
    }


def _channel_info(channel):
    return {
        "number": (channel or {}).get("number"),
        "name": (channel or {}).get("name"),
        "slug": (channel or {}).get("slug"),
        "category": (channel or {}).get("category"),
        "app": (channel or {}).get("app_name"),
        "page": (channel or {}).get("url"),
    }


def _program_info(program):
    if not program:
        return None
    return {
        "title": program.get("title"),
        "start": _fmt_when(program.get("start")),
        "end": _fmt_when(program.get("end")),
        "sports": program.get("sports", False),
    }


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "search_titles",
        "description": (
            "Search the movies and TV series in the vSeeBox Heat VOD and VOD Ultra "
            "catalog. Use before saying whether a title is available, and for "
            "recommendations or browsing by title, actor, type, genre, year, or "
            "minimum IMDb rating. Returns compact results with each title's page URL."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "q": {
                    "type": "string",
                    "description": "Title or cast name, e.g. 'Inception' or 'Tom Hanks'. Leave empty when browsing by filters.",
                },
                "type": {
                    "type": "string",
                    "enum": ["movie", "show"],
                    "description": "Movie or TV series.",
                },
                "genre": {
                    "type": "string",
                    "description": "One genre name, e.g. 'Science Fiction', 'Comedy', 'Drama'.",
                },
                "year_min": {"type": "integer", "description": "Released in or after this year."},
                "year_max": {"type": "integer", "description": "Released in or before this year."},
                "imdb_min": {"type": "number", "description": "Minimum IMDb rating (0-10)."},
                "sort": {
                    "type": "string",
                    "enum": ["relevance", "popular", "trending", "imdb", "rt", "year", "title"],
                    "description": "Result ordering. Default is relevance with q, popular without q.",
                },
                "quality": {
                    "type": "string",
                    "enum": ["4k"],
                    "description": "Use '4k' to show only titles available in 4K.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_title",
        "description": (
            "Get full details for one movie or show from the vSeeBox catalog: "
            "synopsis, cast, ratings, languages, which vSeeBox apps have it, and "
            "upcoming live TV airings. Get type and slug from search_titles first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["movie", "show"],
                    "description": "The title's type, from search_titles.",
                },
                "slug": {
                    "type": "string",
                    "description": "The title's slug, from search_titles, e.g. 'inception-2010'.",
                },
            },
            "required": ["type", "slug"],
        },
    },
    {
        "name": "recently_added",
        "description": (
            "Movies or TV series recently added to the vSeeBox apps, newest first, "
            "with the date each first appeared. Use for 'what's new on vSeeBox?'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["movie", "show"],
                    "description": "Limit to movies or TV series. Omit for both.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "live_now",
        "description": (
            "What is on Heat Live TV now (and next) for each matching channel. Use "
            "for questions like 'what channel is CNN?', 'what's on ESPN?', or "
            "'is a football program on now?'. Returns channel numbers, page URLs, "
            "and program start/end times."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "q": {
                    "type": "string",
                    "description": "Channel name, channel number, call sign, or a program keyword such as 'football' or 'news'.",
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "sports", "local", "news", "movies", "entertainment",
                        "kids", "latino", "canadian", "uk",
                    ],
                    "description": "Optional channel category filter.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "channel_schedule",
        "description": (
            "Upcoming program schedule for one Heat Live TV channel. Use the slug "
            "from live_now results. Times include both ET and UTC."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "slug": {
                    "type": "string",
                    "description": "Channel slug from live_now, e.g. 'cnn'.",
                },
                "hours": {
                    "type": "integer",
                    "description": "How many hours ahead to show (1-24, default 12).",
                },
            },
            "required": ["slug"],
        },
    },
    {
        "name": "sports_games",
        "description": (
            "Upcoming and live sports games with start times and the Heat Live TV "
            "channels showing them. Use for questions about a team, league, or "
            "'what channel is the game on?'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "league": {
                    "type": "string",
                    "enum": ["nfl", "nba", "nhl", "mlb", "ncaaf", "ncaab", "mls"],
                    "description": "Optional league filter. Omit for all leagues.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_vseebox_offer",
        "description": (
            "Get the current vSeeBox device offer shown on watchonvseebox.com: model, "
            "price on eBay, when the price was checked, and any current eBay coupon "
            "code. Use whenever someone asks about buying a vSeeBox, price, deals, "
            "or a coupon."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "search_files",
        "description": (
            "Search the curated Watch on vSeeBox help docs. Use for questions "
            "about how the site works, accounts and sign-in, lists, alerts, watch "
            "history, Trakt sync, comments, the Watch on vSeeBox Android TV app, Play on TV, "
            "the developer API, privacy, deleting an account, and vSeeBox device "
            "or deals pages. Do not use for movie/show catalog lookups or live TV "
            "schedules; use search_titles, live_now, and the other data tools for "
            "those. Returns matching doc paths, titles, and snippets."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What the visitor wants to know, in a few words or a question.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum docs to return (1-10, default 5).",
                    "minimum": 1,
                    "maximum": 10,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_file",
        "description": (
            "Read one help doc by the path returned by search_files. Use when the "
            "snippet is not enough to answer the visitor accurately. Do not guess a "
            "path; call search_files first."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The doc path from a search_files result, e.g. 'trakt.md'.",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_my_lists",
        "description": (
            "Get the signed-in visitor's watchlists: ids, names, counts, and titles. "
            "Use this before adding or removing a title so you use the right list "
            "(usually the default 'Watchlist'). Only works when the visitor is signed "
            "in to watchonvseebox.com."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "add_to_list",
        "description": (
            "Add a movie or show to one of the signed-in visitor's lists. First call "
            "get_my_lists for list_id and search_titles/get_title for the exact title "
            "type and slug or id. If several titles match the visitor's words, ask "
            "which one first. Only add titles the visitor clearly asked for."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "list_id": {
                    "type": "integer",
                    "description": "The target list id from get_my_lists.",
                },
                "type": {
                    "type": "string",
                    "enum": ["movie", "show"],
                    "description": "The title's type from search_titles.",
                },
                "id": {
                    "type": "string",
                    "description": "The title's slug (e.g. 'the-dark-knight-2008') or content id from search_titles/get_title.",
                },
            },
            "required": ["list_id", "type", "id"],
        },
    },
    {
        "name": "remove_from_list",
        "description": (
            "Remove a movie or show from one of the signed-in visitor's lists. Use "
            "get_my_lists for the list_id and title details. Confirm the exact title "
            "and list with the visitor before removing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "list_id": {
                    "type": "integer",
                    "description": "The target list id from get_my_lists.",
                },
                "type": {
                    "type": "string",
                    "enum": ["movie", "show"],
                    "description": "The title's type from get_my_lists/search_titles.",
                },
                "id": {
                    "type": "string",
                    "description": "The title's slug or content id from get_my_lists/search_titles.",
                },
            },
            "required": ["list_id", "type", "id"],
        },
    },
    {
        "name": "transfer_to_agent",
        "description": (
            "Hand the conversation to a human team member. Use when the visitor "
            "explicitly asks for a human, has an account/billing/order issue, is "
            "reporting a bug you cannot resolve, or when you cannot answer after "
            "using the tools. Tell the visitor a human will follow up here."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for the handoff, for the human agent.",
                },
            },
            "required": [],
        },
    },
]


def _tool_search_titles(inp):
    params = {}
    q = str(inp.get("q") or "").strip()
    if q:
        params["q"] = q
    if inp.get("type") in ("movie", "show"):
        params["type"] = inp["type"]
    if inp.get("genre"):
        params["genre"] = str(inp["genre"]).strip()
    for key in ("year_min", "year_max"):
        try:
            if inp.get(key) is not None:
                params[key] = int(inp[key])
        except (TypeError, ValueError):
            pass
    if inp.get("imdb_min") is not None:
        try:
            params["imdb_min"] = float(inp["imdb_min"])
        except (TypeError, ValueError):
            pass
    if inp.get("sort") in ("relevance", "popular", "trending", "imdb", "rt", "year", "title"):
        params["sort"] = inp["sort"]
    if inp.get("quality") == "4k":
        params["quality"] = "4k"
    data = _site_get("/api/v1/titles", params)
    results = data.get("results") or []
    return json.dumps(
        {
            "total": data.get("total", len(results)),
            "returned": min(len(results), 8),
            "results": [_title_summary(t) for t in results[:8]],
            "note": "Use each result's page URL when linking the visitor to it.",
        },
        ensure_ascii=False,
    )


def _tool_get_title(inp):
    kind = str(inp.get("type") or "").strip()
    slug = str(inp.get("slug") or "").strip()
    if kind not in ("movie", "show") or not slug:
        return json.dumps({"error": "type must be movie or show, and slug is required."})
    data = _site_get(f"/api/v1/titles/{kind}/{slug}")
    overview = data.get("overview") or ""
    if len(overview) > 900:
        overview = overview[:897].rstrip() + "..."
    upcoming = []
    for airing in (data.get("upcoming_on_live_tv") or [])[:5]:
        item = dict(airing)
        for key in ("start", "end"):
            if item.get(key):
                item[key] = _fmt_when(item[key])
        upcoming.append(item)
    return json.dumps(
        {
            "title": data.get("title"),
            "type": data.get("type"),
            "slug": data.get("slug"),
            "year": data.get("year"),
            "rated": data.get("rated"),
            "runtime_minutes": data.get("runtime_minutes"),
            "genres": data.get("genres") or [],
            "quality": data.get("quality"),
            "scores": _score_text(data.get("scores")),
            "overview": overview,
            "cast": (data.get("cast") or [])[:10],
            "languages": data.get("languages") or [],
            "available_on": data.get("available_on") or [],
            "streaming_services": data.get("streaming_services") or [],
            "upcoming_on_live_tv": upcoming,
            "page": (data.get("links") or {}).get("page"),
            "note": "Use the page URL when linking the visitor to it.",
        },
        ensure_ascii=False,
    )


def _tool_recently_added(inp):
    params = {"per_page": 10}
    if inp.get("type") in ("movie", "show"):
        params["type"] = inp["type"]
    data = _site_get("/api/v1/new", params)
    results = data.get("results") or []
    out = []
    for t in results[:10]:
        item = _title_summary(t)
        item["added"] = t.get("added")
        out.append(item)
    return json.dumps(
        {"total": data.get("total", len(results)), "returned": len(out), "results": out},
        ensure_ascii=False,
    )


def _tool_live_now(inp):
    params = {"per_page": 12}
    q = str(inp.get("q") or "").strip()
    if q:
        params["q"] = q
    if inp.get("category"):
        params["category"] = str(inp["category"]).strip()
    data = _site_get("/api/v1/live/now", params)
    results = []
    for row in (data.get("results") or [])[:12]:
        results.append(
            {
                "channel": _channel_info(row.get("channel")),
                "on_now": _program_info(row.get("on_now")),
                "next": _program_info(row.get("next")),
            }
        )
    return json.dumps(
        {
            "now": _fmt_when(data.get("now")),
            "total": data.get("total", len(results)),
            "results": results,
            "note": "Channel numbers are the ones in the Heat Live app. Link the visitor to the channel page.",
        },
        ensure_ascii=False,
    )


def _tool_channel_schedule(inp):
    slug = str(inp.get("slug") or "").strip()
    if not slug:
        return json.dumps({"error": "slug is required (from live_now results)."})
    try:
        hours = int(inp.get("hours") or 12)
    except (TypeError, ValueError):
        hours = 12
    hours = max(1, min(24, hours))
    data = _site_get(f"/api/v1/live/channels/{slug}", {"hours": hours})
    schedule = []
    for program in (data.get("schedule") or [])[:24]:
        schedule.append(_program_info(program))
    return json.dumps(
        {
            "channel": _channel_info(data.get("channel")),
            "now": _fmt_when(data.get("now")),
            "schedule": schedule,
            "note": "Times include ET and UTC. Use only the times returned here.",
        },
        ensure_ascii=False,
    )


def _tool_sports_games(inp):
    params = {}
    league = str(inp.get("league") or "").strip().lower()
    if league in ("nfl", "nba", "nhl", "mlb", "ncaaf", "ncaab", "mls"):
        params["league"] = league
    data = _site_get("/api/v1/sports/games", params)
    games = []
    for game in (data.get("games") or [])[:12]:
        channels = [_channel_info(c) for c in (game.get("channels") or [])]
        games.append(
            {
                "league": game.get("league"),
                "start": _fmt_when(game.get("start")),
                "status": game.get("status"),
                "away": game.get("away"),
                "home": game.get("home"),
                "venue": game.get("venue"),
                "channels": channels,
            }
        )
    return json.dumps(
        {
            "now": _fmt_when(data.get("now")),
            "returned": len(games),
            "games": games,
            "note": "If channels is empty, the guide has not listed a channel for that game. Do not guess one.",
        },
        ensure_ascii=False,
    )


def _tool_get_vseebox_offer(_inp):
    base = _api_base()
    headers = {"User-Agent": "WatchOnVSeeBoxChat/1.0"}
    resp = requests.get(base + "/vseebox/", headers=headers, timeout=15)
    resp.raise_for_status()
    page = resp.text

    match = re.search(
        r'<meta[^>]*name=["\']vseebox["\'][^>]*content=["\']([^"\']+)["\']',
        page,
        re.IGNORECASE,
    ) or re.search(
        r'<meta[^>]*content=["\']([^"\']+)["\'][^>]*name=["\']vseebox["\']',
        page,
        re.IGNORECASE,
    )
    result = {
        "page": base + "/vseebox/",
        "coupon_page": base + "/vseebox/coupon/",
        "note": (
            "Prices are from eBay sellers and may change. Share the page links and "
            "coupon code; do not say the price is guaranteed."
        ),
    }
    if match:
        parts = html.unescape(match.group(1)).split("|")
        if len(parts) >= 3:
            result["price"] = parts[1]
            result["price_checked"] = parts[2]
        if len(parts) >= 7:
            result["model"] = parts[6]

    coupon = re.search(r'data-copy-code=["\']([^"\']+)["\']', page)
    if coupon:
        result["coupon_code"] = html.unescape(coupon.group(1))
    discount = re.search(r"\$([0-9]+(?:\.[0-9]{2})?) off coupon", page, re.IGNORECASE)
    if discount:
        result["coupon_discount"] = "$" + discount.group(1)
    if not match and not result.get("coupon_code"):
        result["error"] = "Could not read the current offer; share the page link."
    return json.dumps(result, ensure_ascii=False)


# ---------------------------------------------------------------------------
# GitHub-backed help docs (private repo, allowlisted folder)
# ---------------------------------------------------------------------------

DOC_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "my", "of", "on",
    "or", "our", "that", "the", "this", "to", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
}


def _github_api_base():
    return _env("VSEEBOX_GITHUB_API_URL", "https://api.github.com").rstrip("/")


def _github_get_contents(repo, path, ref):
    url = (
        _github_api_base()
        + "/repos/"
        + repo
        + "/contents/"
        + quote(path, safe="/")
    )
    resp = requests.get(
        url,
        headers={
            "Authorization": "Bearer " + _docs_token(),
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "WatchOnVSeeBoxChat/1.0",
        },
        params={"ref": ref},
        timeout=20,
    )
    if resp.status_code == 404:
        raise RuntimeError("The help docs folder was not found on GitHub.")
    if resp.status_code in (401, 403):
        raise RuntimeError(
            "GitHub refused the help docs request. Check the docs token's repo access and rate limit."
        )
    resp.raise_for_status()
    return resp.json()


def _doc_entry(rel_path, content):
    lines = content.splitlines()
    title = ""
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            break
    if not title:
        title = (
            os.path.splitext(os.path.basename(rel_path))[0]
            .replace("-", " ")
            .replace("_", " ")
            .title()
        )
    headings = " ".join(
        line.strip().lstrip("#").strip()
        for line in lines
        if line.strip().startswith("#")
    )
    return {
        "path": rel_path,
        "title": title,
        "content": content,
        "lower": content.lower(),
        "title_lower": title.lower(),
        "headings_lower": headings.lower(),
    }


def _collect_docs(repo, root, ref):
    files = []

    def walk(path, depth):
        if depth > 4:
            return
        items = _github_get_contents(repo, path, ref)
        if isinstance(items, dict):
            items = [items]
        for item in items:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            item_path = item.get("path") or ""
            if kind == "dir":
                walk(item_path, depth + 1)
                continue
            if kind != "file":
                continue
            if not item_path.lower().endswith(DOC_EXTENSIONS):
                continue
            if item_path.startswith(root + "/"):
                rel_path = item_path[len(root) + 1 :]
            else:
                rel_path = item.get("name") or item_path
            if not rel_path or ".." in rel_path.split("/"):
                continue
            data = item
            if not (isinstance(data.get("content"), str) and data.get("encoding") == "base64"):
                data = _github_get_contents(repo, item_path, ref)
            encoded = data.get("content") if isinstance(data, dict) else None
            if not isinstance(encoded, str) or not encoded:
                continue
            try:
                content = base64.b64decode(encoded).decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001
                logging.exception("vseebox docs: could not decode %s", rel_path)
                continue
            files.append(_doc_entry(rel_path, content))

    walk(root, 0)
    files.sort(key=lambda doc: doc["path"].lower())
    return files


def _read_local_docs(repo_dir, root):
    base = Path(repo_dir) / root
    if not base.is_dir():
        raise RuntimeError("The local help docs folder is missing: " + str(base))
    docs = []
    for path in sorted(base.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() not in DOC_EXTENSIONS:
            continue
        rel = path.relative_to(base).as_posix()
        if not rel or ".." in rel.split("/"):
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        docs.append(_doc_entry(rel, content))
    docs.sort(key=lambda doc: doc["path"].lower())
    return docs


def _load_local_docs(repo_dir, root, ref):
    git_env = dict(os.environ)
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        fetch = subprocess.run(
            ["git", "-C", repo_dir, "fetch", "--depth", "1", "origin", ref],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            env=git_env,
        )
        if fetch.returncode != 0:
            raise RuntimeError(
                (fetch.stderr or fetch.stdout or "git fetch failed").strip()[:300]
            )
        reset = subprocess.run(
            ["git", "-C", repo_dir, "reset", "--hard", "FETCH_HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            env=git_env,
        )
        if reset.returncode != 0:
            raise RuntimeError(
                (reset.stderr or reset.stdout or "git reset failed").strip()[:300]
            )
    except Exception as exc:  # noqa: BLE001
        logging.warning(
            "vseebox docs git refresh failed; using existing local checkout: %s",
            exc,
        )
    return _read_local_docs(repo_dir, root)


def _load_docs(force=False):
    local_repo = _docs_local_repo()
    if not local_repo and not _docs_token():
        raise RuntimeError("Help docs search is not configured yet.")
    repo = _docs_repo()
    root = _docs_path()
    ref = _docs_ref()
    key = ("local", local_repo, root) if local_repo else (repo, root, ref)
    now = time.time()
    with _docs_lock:
        if (
            not force
            and _docs_cache["key"] == key
            and _docs_cache["files"] is not None
            and now < _docs_cache["expires"]
        ):
            return _docs_cache["files"]
        try:
            if local_repo:
                files = _load_local_docs(local_repo, root, ref)
                source = local_repo
            else:
                files = _collect_docs(repo, root, ref)
                source = repo
            _docs_cache.update(
                {"key": key, "expires": now + _docs_ttl(), "files": files}
            )
            logging.info(
                "vseebox docs loaded count=%s source=%s path=%s",
                len(files),
                source,
                root,
            )
            return files
        except Exception:  # noqa: BLE001
            if _docs_cache["key"] == key and _docs_cache["files"] is not None:
                logging.exception("vseebox docs refresh failed; using cached copy")
                return _docs_cache["files"]
            raise


def _search_terms(query):
    raw = re.findall(r"[a-z0-9]+", (query or "").lower())
    terms = [term for term in raw if len(term) > 1 and term not in DOC_STOPWORDS]
    return terms or raw


def _doc_snippet(text, terms, before=110, after=190):
    lower = text.lower()
    positions = [lower.find(term) for term in terms]
    positions = [pos for pos in positions if pos >= 0]
    index = min(positions) if positions else 0
    start = max(0, index - before)
    end = min(len(text), index + after)
    snippet = re.sub(r"\s+", " ", text[start:end]).strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


def _tool_search_files(inp):
    query = str(inp.get("query") or "").strip()
    if not query:
        return json.dumps({"error": "query is required."})
    try:
        limit = int(inp.get("limit") or 5)
    except (TypeError, ValueError):
        limit = 5
    limit = max(1, min(10, limit))
    try:
        docs = _load_docs()
    except Exception as exc:  # noqa: BLE001
        logging.warning("vseebox docs search unavailable: %s", exc)
        return json.dumps({"error": str(exc)})
    terms = _search_terms(query)
    phrase = re.sub(r"\s+", " ", query.lower()).strip()
    scored = []
    for doc in docs:
        score = 0
        for term in set(terms):
            if term in doc["title_lower"]:
                score += 8
            elif term in doc["path"].lower():
                score += 4
            if term in doc["headings_lower"]:
                score += 3
            count = doc["lower"].count(term)
            if count:
                score += min(count, 5)
        if len(phrase) > 3:
            if phrase in doc["title_lower"]:
                score += 10
            elif phrase in doc["lower"]:
                score += 4
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda pair: (-pair[0], pair[1]["title"].lower()))
    results = [
        {
            "path": doc["path"],
            "title": doc["title"],
            "snippet": _doc_snippet(doc["content"], terms),
        }
        for _score, doc in scored[:limit]
    ]
    return json.dumps(
        {
            "query": query,
            "returned": len(results),
            "results": results,
            "note": (
                "These are internal help docs. Answer in your own words and link "
                "to public watchonvseebox.com pages, not GitHub or doc paths."
            ),
        },
        ensure_ascii=False,
    )


def _tool_read_file(inp):
    path = str(inp.get("path") or "").strip()
    root = _docs_path()
    clean = path.lstrip("/")
    if clean.startswith(root + "/"):
        clean = clean[len(root) + 1 :]
    parts = clean.split("/")
    if not clean or ".." in parts or "\\" in clean:
        return json.dumps({"error": "Invalid document path."})
    try:
        docs = _load_docs()
    except Exception as exc:  # noqa: BLE001
        logging.warning("vseebox docs read unavailable: %s", exc)
        return json.dumps({"error": str(exc)})
    doc = next((d for d in docs if d["path"] == clean), None)
    if doc is None:
        lowered = clean.lower()
        doc = next((d for d in docs if d["path"].lower() == lowered), None)
    if doc is None:
        return json.dumps(
            {
                "error": "No such help doc. Use search_files to find a valid path.",
                "available": [d["path"] for d in docs],
            }
        )
    content = doc["content"]
    truncated = len(content) > MAX_DOC_CHARS
    if truncated:
        content = content[:MAX_DOC_CHARS]
    return json.dumps(
        {
            "path": doc["path"],
            "title": doc["title"],
            "content": content,
            "truncated": truncated,
            "note": (
                "These are internal help docs. Answer in your own words and link "
                "to public watchonvseebox.com pages, not GitHub or doc paths."
            ),
        },
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# Signed-in account tools (server-to-server with movie-catalog)
# ---------------------------------------------------------------------------


def _not_signed_in():
    return json.dumps(
        {
            "error": "not_signed_in",
            "message": (
                "This visitor is not signed in to watchonvseebox.com. Ask them "
                "to sign in on the site first, then try again."
            ),
        }
    )


def _site_account_request(method, path, user_id, timeout=15):
    secret = _chat_bot_secret()
    if not secret:
        raise RuntimeError("Account tools are not configured.")
    resp = requests.request(
        method,
        _api_base() + path,
        headers={
            "x-chat-bot-secret": secret,
            "x-chat-bot-user": str(user_id),
            "Accept": "application/json",
            "User-Agent": "WatchOnVSeeBoxChat/1.0",
        },
        timeout=timeout,
    )
    if resp.status_code >= 400:
        detail = ""
        try:
            error = resp.json().get("error")
            if isinstance(error, dict):
                error = error.get("message")
            if error:
                detail = f": {error}"
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(
            f"The account service returned HTTP {resp.status_code}{detail}."
        )
    if resp.status_code == 204:
        return {}
    try:
        return resp.json()
    except ValueError:
        return {}


def _tool_get_my_lists(_inp, chat_user_id):
    if not chat_user_id:
        return _not_signed_in()
    data = _site_account_request("GET", "/api/chat/account/lists", chat_user_id)
    return json.dumps(data, ensure_ascii=False)


def _list_item_tool(inp, chat_user_id, add):
    if not chat_user_id:
        return _not_signed_in()
    try:
        list_id = int(inp.get("list_id"))
    except (TypeError, ValueError):
        return json.dumps({"error": "list_id must be an integer from get_my_lists."})
    kind = str(inp.get("type") or "").strip()
    ident = str(inp.get("id") or "").strip()
    if kind not in ("movie", "show") or not ident:
        return json.dumps({"error": "type must be movie or show, and id is required."})
    path = (
        f"/api/chat/account/lists/{list_id}/items/{kind}/"
        + quote(ident, safe="")
    )
    _site_account_request("POST" if add else "DELETE", path, chat_user_id)
    return json.dumps(
        {
            "ok": True,
            "action": "added" if add else "removed",
            "list_id": list_id,
            "type": kind,
            "id": ident,
        }
    )


def _execute_tool(name, tool_input, chat_user_id=None):
    try:
        if name == "search_titles":
            return _tool_search_titles(tool_input or {})
        if name == "get_title":
            return _tool_get_title(tool_input or {})
        if name == "recently_added":
            return _tool_recently_added(tool_input or {})
        if name == "live_now":
            return _tool_live_now(tool_input or {})
        if name == "channel_schedule":
            return _tool_channel_schedule(tool_input or {})
        if name == "sports_games":
            return _tool_sports_games(tool_input or {})
        if name == "get_vseebox_offer":
            return _tool_get_vseebox_offer(tool_input or {})
        if name == "search_files":
            return _tool_search_files(tool_input or {})
        if name == "read_file":
            return _tool_read_file(tool_input or {})
        if name == "get_my_lists":
            return _tool_get_my_lists(tool_input or {}, chat_user_id)
        if name == "add_to_list":
            return _list_item_tool(tool_input or {}, chat_user_id, True)
        if name == "remove_from_list":
            return _list_item_tool(tool_input or {}, chat_user_id, False)
        if name == "transfer_to_agent":
            return (
                "Handoff requested. Tell the visitor a human team member will "
                "follow up in this chat, then stop."
            )
        return json.dumps({"error": f"Unknown tool: {name}"})
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        logging.warning("vseebox tool %s HTTP error %s", name, status)
        return json.dumps(
            {"error": f"The site API returned an error (HTTP {status}). Try again or transfer to a human."}
        )
    except Exception as exc:  # noqa: BLE001
        logging.exception("vseebox tool %s failed", name)
        return json.dumps({"error": f"The tool failed: {exc}"})


# ---------------------------------------------------------------------------
# Chatwoot helpers
# ---------------------------------------------------------------------------


def _chatwoot_get_messages(account_id, conversation_id):
    token = _user_token()
    if not token:
        return []
    url = (
        f"{_chatwoot_url()}/api/v1/accounts/{account_id}"
        f"/conversations/{conversation_id}/messages"
    )
    collected = {}
    before = None
    while len(collected) < MAX_HISTORY_MESSAGES:
        params = {"before": before} if before is not None else {}
        resp = requests.get(
            url,
            headers={"api-access-token": token},
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        page = resp.json().get("payload", [])
        if not page:
            break
        ids = [m.get("id") for m in page if m.get("id") is not None]
        for message in page:
            if message.get("id") is not None:
                collected[message["id"]] = message
        oldest = min(ids) if ids else None
        if oldest is None or (before is not None and oldest >= before):
            break
        before = oldest
    messages = sorted(collected.values(), key=lambda m: m.get("id", 0))
    return messages[-MAX_HISTORY_MESSAGES:]


def _history_to_messages(raw_messages, current_content):
    messages = []
    for raw in raw_messages:
        if raw.get("private"):
            continue
        content = _strip_html(raw.get("content") or "")
        if not content:
            continue
        message_type = raw.get("message_type")
        if message_type in (0, "incoming"):
            role = "user"
        elif message_type in (1, "outgoing"):
            role = "assistant"
        else:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": role, "content": content})
    if not messages or messages[-1]["role"] != "user" or messages[-1]["content"] != current_content:
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] += "\n" + current_content
        else:
            messages.append({"role": "user", "content": current_content})
    while messages and messages[0]["role"] != "user":
        messages.pop(0)
    return messages or [{"role": "user", "content": current_content}]


def _send_chatwoot_message(account_id, conversation_id, content, token):
    if not token:
        raise RuntimeError("Chatwoot token is not configured")
    url = (
        f"{_chatwoot_url()}/api/v1/accounts/{account_id}"
        f"/conversations/{conversation_id}/messages"
    )
    resp = requests.post(
        url,
        json={"content": content},
        headers={"Content-Type": "application/json", "api-access-token": token},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def _send_private_note(account_id, conversation_id, content):
    token = _user_token()
    if not token:
        return None
    url = (
        f"{_chatwoot_url()}/api/v1/accounts/{account_id}"
        f"/conversations/{conversation_id}/messages"
    )
    resp = requests.post(
        url,
        json={"content": content, "private": True},
        headers={"Content-Type": "application/json", "api-access-token": token},
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()


def _handoff(account_id, conversation_id, messages, reason=""):
    """Assign the configured human agent (if any), open the chat, leave a note."""
    token = _user_token()
    headers = {"Content-Type": "application/json", "api-access-token": token}
    base = f"{_chatwoot_url()}/api/v1/accounts/{account_id}/conversations/{conversation_id}"

    agent_id = _env("VSEEBOX_HANDOFF_AGENT_ID")
    if agent_id:
        # Assign as the AgentBot, not as the human. If we use the human's own
        # token Chatwoot sees a self-assignment and suppresses the assignment
        # notification (and its phone push).
        assign_headers = {
            "Content-Type": "application/json",
            "api-access-token": _bot_token() or token,
        }
        try:
            resp = requests.post(
                base + "/assignments",
                json={"assignee_id": int(agent_id), "assignee_type": "User"},
                headers=assign_headers,
                timeout=10,
            )
            resp.raise_for_status()
        except Exception:
            logging.exception("vseebox handoff assignment failed")
    try:
        resp = requests.post(
            base + "/toggle_status",
            json={"status": "open"},
            headers=headers,
            timeout=10,
        )
        resp.raise_for_status()
    except Exception:
        logging.exception("vseebox handoff status update failed")

    lines = []
    if reason:
        lines.append(f"Bot handoff reason: {reason}")
    lines.append("Recent conversation:")
    for message in messages[-6:]:
        who = "Visitor" if message.get("role") == "user" else "Bot"
        text = (message.get("content") or "")[:400]
        lines.append(f"{who}: {text}")
    try:
        _send_private_note(account_id, conversation_id, "\n\n".join(lines))
    except Exception:
        logging.exception("vseebox handoff note failed")


# ---------------------------------------------------------------------------
# Prompt and model loop
# ---------------------------------------------------------------------------


def _system_prompt(chat_user_id=None):
    now = datetime.now(timezone.utc)
    et = now.astimezone(ET)
    hour = et.strftime("%I").lstrip("0") or "12"
    et_now = f"{et.strftime('%A, %B')} {et.day}, {et.strftime('%Y')} {hour}:{et.strftime('%M %p')} ET"
    utc_now = now.strftime("%A, %B %d, %Y %H:%M UTC")
    account_note = (
        "VISITOR ACCOUNT:\n"
        "- The visitor is signed in to a watchonvseebox.com account and their "
        "identity is verified. You can use get_my_lists, add_to_list, and "
        "remove_from_list for their own lists. Use them only when the visitor asks "
        "about their lists or watchlist. Always resolve the title first with "
        "search_titles/get_title; if several titles match, ask which one before "
        "adding or removing. Only add or remove titles the visitor clearly asked "
        "for. For removals, confirm the exact title and list first. After a "
        "successful add/remove, confirm in one sentence with the list name and "
        "title.\n\n"
        if chat_user_id
        else "VISITOR ACCOUNT:\n"
        "- The visitor is not signed in to watchonvseebox.com. If they ask to add "
        "or remove something from their watchlist, tell them to sign in on "
        "watchonvseebox.com first and ask again. Never mention tools or APIs.\n\n"
    )
    return (
        account_note
        + 
        "You are the Watch on vSeeBox website assistant, an independent guide to "
        "what's on vSeeBox. You are not affiliated with vSeeBox or HeatVOD. You do "
        "not stream or sell content; you help visitors find movies and shows, "
        "check what's on live TV and sports, explain the site, and share the "
        "current vSeeBox offer.\n\n"
        f"Current time: {et_now} ({utc_now}).\n\n"
        "TOOLS AND ACCURACY:\n"
        "- Always use search_titles before claiming a title is or isn't in the catalog. "
        "Use get_title for cast, plot, ratings, which apps have it, and airings.\n"
        "- Use recently_added for 'what's new'; live_now for channels or what's on now; "
        "channel_schedule for a channel's upcoming programs; sports_games for games and "
        "their channels; get_vseebox_offer for price/coupon questions.\n"
        "- For how the site works, accounts/sign-in, lists, alerts, watch history, Trakt, "
        "comments, the Watch on vSeeBox Android TV app, Play on TV, the developer API, privacy, "
        "deleting an account, or device/deals help, use search_files and call read_file "
        "when the snippet is not enough. Answer from what those docs return; don't invent "
        "features. Link visitors to public watchonvseebox.com pages, never to GitHub or "
        "internal doc paths.\n"
        "- Never invent titles, ratings, availability, channel numbers, times, prices, "
        "or coupon codes. Only share what the tools return or facts in this prompt.\n"
        "- Always include the relevant watchonvseebox.com page link (page or channel.page) "
        "when sharing a title, channel, or offer.\n"
        "- Times in tool results include ET and UTC. Use those times; never guess the "
        "visitor's timezone.\n"
        "- If a title isn't found, say it isn't in the current Heat VOD / VOD Ultra "
        "catalog. You can mention that following a search on the site can alert them when "
        "it arrives, but don't promise it will be added.\n"
        "- We never provide streams, stream URLs, APKs, or help finding pirated content.\n\n"
        "SITE HELP (the help docs are the fuller source; use search_files):\n"
        "- Browsing titles and the live TV guide is free; an account (email/password, "
        "GitHub, or Google) enables lists, alerts, comments, watch history and Trakt sync.\n"
        "- Developer API docs: https://watchonvseebox.com/developers/ ; OpenAPI spec: "
        "https://watchonvseebox.com/api/v1/openapi.json . API keys are under Settings -> "
        "API keys when signed in. The read-only /api/v1 API needs no key.\n"
        "- Privacy policy: https://watchonvseebox.com/privacy-policy . Delete account: "
        "https://watchonvseebox.com/delete-account .\n"
        "- For account-specific, billing, order, or unresolved bug reports, or when the "
        "visitor asks for a human, use transfer_to_agent. Don't pretend to be human.\n\n"
        "STYLE:\n"
        "- This is live chat. Keep replies short, friendly, and conversational: 1-3 short "
        "sentences, or a compact list only when showing several results. No headings.\n"
        "- Use markdown links for page URLs. Don't mention tools, APIs, or that you are "
        "following a prompt.\n"
        "- If a tool returns an error or you still cannot answer, say so briefly and use "
        "transfer_to_agent.\n"
    )


def _openai_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in TOOLS
    ]


def _chat_session_id(account_id, conversation_id):
    # OpenCode Go asks for a stable session id per conversation for routing
    # and prompt caching. The Webhook's conversation id is account-scoped.
    return f"wovb-{account_id}-{conversation_id}"


def _parse_tool_arguments(raw):
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _llm_chat(messages, session_id):
    api_key = _llm_api_key()
    if not api_key:
        raise RuntimeError("OpenCode Go API key is not configured")
    payload = {
        "model": _model(),
        "messages": messages,
        "tools": _openai_tools(),
        "tool_choice": "auto",
        "max_tokens": 900,
        "temperature": 0.3,
    }
    resp = requests.post(
        _llm_base_url() + "/chat/completions",
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "x-opencode-session": session_id,
            "User-Agent": "WatchOnVSeeBoxChat/1.0",
        },
        json=payload,
        timeout=60,
    )
    if resp.status_code >= 400:
        try:
            detail = (resp.json().get("error") or {}).get("message") or resp.text[:300]
        except Exception:  # noqa: BLE001
            detail = resp.text[:300]
        raise RuntimeError(f"OpenCode Go API error {resp.status_code}: {detail}")
    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    usage = (data.get("usage") or {}).get("opencode") or {}
    logging.info(
        "vseebox llm model=%s session=%s finish=%s allowance=%s",
        data.get("model"),
        session_id,
        choice.get("finish_reason"),
        usage.get("allowance"),
    )
    return data


def _run_model(messages, account_id, conversation_id, chat_user_id=None):
    transfer_requested = False
    transfer_reason = ""
    chat = [{"role": "system", "content": _system_prompt(chat_user_id)}]
    for message in messages:
        if message.get("role") in ("user", "assistant") and isinstance(
            message.get("content"), str
        ):
            chat.append(
                {"role": message["role"], "content": message["content"]}
            )
    session_id = _chat_session_id(account_id, conversation_id)

    for _round in range(MAX_TOOL_ROUNDS):
        data = _llm_chat(chat, session_id)
        choices = data.get("choices") or []
        if not choices:
            return FALLBACK_REPLY, True, "empty model response"
        message = choices[0].get("message") or {}
        content = (message.get("content") or "").strip()
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return content or FALLBACK_REPLY, transfer_requested, transfer_reason

        assistant = {
            "role": "assistant",
            "content": message.get("content") or "",
            "tool_calls": tool_calls,
        }
        # DeepSeek reasoning models may return reasoning_content alongside
        # tool calls; preserving it keeps the tool loop within one turn.
        if message.get("reasoning_content"):
            assistant["reasoning_content"] = message["reasoning_content"]
        chat.append(assistant)
        for call in tool_calls:
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            tool_input = _parse_tool_arguments(function.get("arguments"))
            result = _execute_tool(name, tool_input, chat_user_id)
            if name == "transfer_to_agent":
                transfer_requested = True
                transfer_reason = str(tool_input.get("reason") or "")
            chat.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "name": name,
                    "content": result,
                }
            )
            logging.info(
                "vseebox tool=%s conversation=%s input=%s result=%s",
                name,
                conversation_id,
                json.dumps(tool_input, default=str)[:300],
                str(result)[:300],
            )

    return FALLBACK_REPLY, True, "tool loop limit reached"


# ---------------------------------------------------------------------------
# Webhook
# ---------------------------------------------------------------------------


def _seen_before(message_id):
    if message_id is None:
        return False
    now = time.time()
    with _seen_lock:
        while _seen_messages and now - next(iter(_seen_messages.values())) > 900:
            _seen_messages.popitem(last=False)
        if message_id in _seen_messages:
            return True
        _seen_messages[message_id] = now
        return False


def _conversation_lock(conversation_id):
    with _conversation_locks_guard:
        if conversation_id not in _conversation_locks:
            _conversation_locks[conversation_id] = threading.Lock()
        return _conversation_locks[conversation_id]


def _process_incoming(account_id, conversation_id, content, chat_user_id=None):
    """Generate and send the reply. Runs after the webhook has been acked."""
    lock = _conversation_lock(conversation_id)
    with lock:
        try:
            raw_messages = _chatwoot_get_messages(account_id, conversation_id)
            messages = _history_to_messages(raw_messages, content)
            handoff_messages = [dict(message) for message in messages]
            reply, transfer_requested, transfer_reason = _run_model(
                messages, account_id, conversation_id, chat_user_id=chat_user_id
            )
            _send_chatwoot_message(
                account_id, conversation_id, reply, _bot_token()
            )
            if transfer_requested:
                _handoff(
                    account_id, conversation_id, handoff_messages, transfer_reason
                )
        except Exception:  # noqa: BLE001
            logging.exception(
                "vseebox bot failed account=%s conversation=%s",
                account_id,
                conversation_id,
            )
            try:
                _send_chatwoot_message(
                    account_id,
                    conversation_id,
                    FALLBACK_REPLY,
                    _bot_token(),
                )
            except Exception:  # noqa: BLE001
                logging.exception("vseebox fallback reply failed")
            try:
                _handoff(
                    account_id,
                    conversation_id,
                    [{"role": "user", "content": content}],
                    "bot error",
                )
            except Exception:  # noqa: BLE001
                logging.exception("vseebox error handoff failed")


def _start_worker(account_id, conversation_id, content, chat_user_id=None):
    """Run the model/tool loop off the webhook request.

    Chatwoot's AgentBot webhook times out after 5 seconds and marks the
    conversation as errored on a slow reply. We ack immediately and reply
    through the Chatwoot API from a background thread.
    """
    async_mode = _env("VSEEBOX_WEBHOOK_ASYNC", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if not async_mode:
        _process_incoming(account_id, conversation_id, content, chat_user_id)
        return
    worker = threading.Thread(
        target=_process_incoming,
        args=(account_id, conversation_id, content, chat_user_id),
        name=f"vseebox-chat-{conversation_id}",
        daemon=True,
    )
    worker.start()


def _verified_chat_user_id(conversation, sender):
    """The site user id, only when Chatwoot verifies the HMAC identity."""
    meta = (conversation or {}).get("meta") or {}
    if meta.get("hmac_verified") is not True:
        return None
    identifier = str((sender or {}).get("identifier") or "").strip()
    prefix = "wovb-user-"
    if not identifier.startswith(prefix):
        return None
    try:
        user_id = int(identifier[len(prefix) :])
    except ValueError:
        return None
    return user_id if user_id > 0 else None


@vseebox_bp.route("/vseebox/webhook", methods=["POST"])
def vseebox_webhook():
    data = request.get_json(silent=True) or {}

    secret = _env("VSEEBOX_WEBHOOK_SECRET")
    if secret and request.args.get("secret", "") != secret:
        return jsonify({"error": "forbidden"}), 403

    if data.get("event") != "message_created":
        return jsonify({"status": "ignored", "reason": "not message_created"}), 200

    message_type = data.get("message_type")
    if message_type not in ("incoming", 0):
        return jsonify({"status": "ignored", "reason": "not incoming"}), 200
    if data.get("private"):
        return jsonify({"status": "ignored", "reason": "private note"}), 200

    account = data.get("account") or {}
    account_id = account.get("id")
    configured_account = _account_id()
    if not configured_account or account_id != configured_account:
        return jsonify({"status": "ignored", "reason": "wrong account"}), 200

    conversation = data.get("conversation") or {}
    conversation_id = conversation.get("id")
    if not conversation_id:
        return jsonify({"error": "missing conversation id"}), 400

    # A human owns the chat (assigned or labeled) — stay out of the way.
    meta = conversation.get("meta") or {}
    assignee = (
        conversation.get("assignee")
        or conversation.get("assignee_id")
        or meta.get("assignee")
        or meta.get("assignee_id")
    )
    if assignee:
        return jsonify({"status": "ignored", "reason": "assigned to agent"}), 200
    labels = conversation.get("labels") or []
    if isinstance(labels, list):
        label_names = {
            label if isinstance(label, str) else (label or {}).get("title")
            for label in labels
        }
        if HANDOFF_LABEL in label_names:
            return jsonify({"status": "ignored", "reason": "handed off"}), 200

    message_id = data.get("id")
    if _seen_before(message_id):
        return jsonify({"status": "ignored", "reason": "duplicate"}), 200

    content = _strip_html(data.get("content") or "")
    if not content:
        return jsonify({"status": "ignored", "reason": "empty message"}), 200
    if len(content) > 4000:
        content = content[:4000]

    chat_user_id = _verified_chat_user_id(conversation, data.get("sender") or {})
    _start_worker(account_id, conversation_id, content, chat_user_id)
    return jsonify({"status": "accepted"}), 200
