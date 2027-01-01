#!/usr/bin/env python3
"""Unit tests for the Watch on vSeeBox Chatwoot bot (no real API calls)."""

import base64
import copy
import json
import os
import unittest
from unittest.mock import patch

from flask import Flask

import vseebox_chat as vc


class FakeResponse:
    def __init__(self, payload=None, text="", status_code=200):
        self._payload = payload
        self.text = text
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeLLM:
    """Stands in for _llm_chat: returns canned OpenAI-style completions."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, messages, session_id):
        self.calls.append(
            {"messages": copy.deepcopy(messages), "session_id": session_id}
        )
        return self.responses.pop(0)


def tool_call_response(name, arguments, call_id="call_1", reasoning="thinking"):
    return {
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": reasoning,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            },
                        }
                    ],
                },
            }
        ],
    }


def text_response(text):
    return {
        "model": "deepseek-v4.1-flash",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
    }


class VSeeBoxBotTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            {
                "VSEEBOX_CHATWOOT_ACCOUNT_ID": "14",
                "VSEEBOX_CHATWOOT_BOT_TOKEN": "bot-token",
                "CHATWOOT_USER_TOKEN": "user-token",
                "CHATWOOT_URL": "https://chat.inceptify.com",
                "VSEEBOX_WEBHOOK_SECRET": "s3cret",
                "VSEEBOX_HANDOFF_AGENT_ID": "42",
                "VSEEBOX_API_BASE": "https://watchonvseebox.com",
                "VSEEBOX_WEBHOOK_ASYNC": "0",
                "VSEEBOX_LLM_API_KEY": "test-key",
                "VSEEBOX_CHAT_BOT_SECRET": "site-secret",
            },
            clear=False,
        )
        self.env.start()
        vc._seen_messages.clear()
        vc._conversation_locks.clear()
        vc._docs_cache.update({"key": None, "expires": 0.0, "files": None})
        self.app = Flask(__name__)
        self.app.register_blueprint(vc.vseebox_bp)
        self.client = self.app.test_client()

    def tearDown(self):
        self.env.stop()

    def payload(self, **overrides):
        data = {
            "event": "message_created",
            "id": 101,
            "message_type": "incoming",
            "content": "Is Inception on vSeeBox?",
            "private": False,
            "account": {"id": 14},
            "conversation": {"id": 55, "assignee": None, "labels": []},
            "sender": {"name": "Visitor", "email": "visitor@example.com"},
        }
        data.update(overrides)
        return data

    def test_ignores_outgoing_and_wrong_secret(self):
        resp = self.client.post(
            "/vseebox/webhook?secret=s3cret",
            json=self.payload(message_type="outgoing"),
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["reason"], "not incoming")

        resp = self.client.post(
            "/vseebox/webhook?secret=wrong", json=self.payload()
        )
        self.assertEqual(resp.status_code, 403)

    def test_ignores_assigned_conversation(self):
        for conversation in (
            {"id": 55, "assignee": {"id": 42}},
            {"id": 55, "meta": {"assignee": {"id": 42, "name": "Zeb"}}},
        ):
            resp = self.client.post(
                "/vseebox/webhook?secret=s3cret",
                json=self.payload(id=102, conversation=conversation),
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.get_json()["reason"], "assigned to agent")

    def test_tool_call_then_reply(self):
        fake = FakeLLM(
            [
                tool_call_response(
                    "search_titles", '{"q": "Inception", "type": "movie"}'
                ),
                text_response(
                    "Yes — Inception (2010) is in the catalog. "
                    "See https://watchonvseebox.com/movies/inception-2010/."
                ),
            ]
        )
        posted = []

        def fake_get(url, params=None, headers=None, timeout=None):
            if url.endswith("/conversations/55/messages"):
                return FakeResponse(
                    {
                        "payload": [
                            {
                                "id": 101,
                                "message_type": "incoming",
                                "content": "Is Inception on vSeeBox?",
                                "private": False,
                            }
                        ]
                    }
                )
            if url.endswith("/api/v1/titles"):
                self.assertEqual(params.get("q"), "Inception")
                return FakeResponse(
                    {
                        "total": 1,
                        "results": [
                            {
                                "title": "Inception",
                                "type": "movie",
                                "slug": "inception-2010",
                                "year": 2010,
                                "genres": ["Action", "Science Fiction"],
                                "quality": "1080p",
                                "scores": {"imdb": 8.8, "rotten_tomatoes": 87.0},
                                "links": {
                                    "page": "https://watchonvseebox.com/movies/inception-2010/"
                                },
                            }
                        ],
                    }
                )
            self.fail(f"unexpected GET {url}")

        def fake_post(url, json=None, headers=None, timeout=None):
            posted.append((url, json, headers))
            return FakeResponse({"id": 1})

        with patch.object(vc, "_llm_chat", side_effect=fake), patch.object(
            vc.requests, "get", side_effect=fake_get
        ), patch.object(vc.requests, "post", side_effect=fake_post):
            resp = self.client.post(
                "/vseebox/webhook?secret=s3cret", json=self.payload()
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "accepted")
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[0]["session_id"], "wovb-14-55")
        self.assertEqual(fake.calls[0]["messages"][0]["role"], "system")
        tool_names = [
            t["function"]["name"] for t in vc._openai_tools()
        ]
        self.assertIn("search_titles", tool_names)
        self.assertTrue(all(t["type"] == "function" for t in vc._openai_tools()))

        second_messages = fake.calls[1]["messages"]
        assistant = next(m for m in second_messages if m["role"] == "assistant")
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(assistant["reasoning_content"], "thinking")
        tool_result = second_messages[-1]
        self.assertEqual(tool_result["role"], "tool")
        self.assertEqual(tool_result["tool_call_id"], "call_1")
        self.assertIn("inception-2010", tool_result["content"])
        self.assertIn("Inception", tool_result["content"])

        reply = posted[0]
        self.assertTrue(reply[0].endswith("/conversations/55/messages"))
        self.assertIn("Inception (2010)", reply[1]["content"])
        self.assertEqual(reply[2]["api-access-token"], "bot-token")

    def test_llm_chat_uses_opencode_go_endpoint_and_session(self):
        fake = FakeResponse(
            {
                "model": "deepseek-v4.1-flash",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "OK"},
                    }
                ],
            }
        )
        with patch.object(vc.requests, "post", return_value=fake) as post:
            result = vc._llm_chat([{"role": "user", "content": "hi"}], "wovb-14-55")

        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        args, kwargs = post.call_args
        self.assertEqual(
            args[0], "https://opencode.ai/inference/go/openai/v1/chat/completions"
        )
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["headers"]["x-opencode-session"], "wovb-14-55")
        self.assertEqual(kwargs["headers"]["User-Agent"], "WatchOnVSeeBoxChat/1.0")
        self.assertEqual(kwargs["json"]["model"], "deepseek-v4.1-flash")
        self.assertEqual(kwargs["json"]["tool_choice"], "auto")
        self.assertEqual(kwargs["json"]["tools"][0]["type"], "function")

    def test_offer_parsing(self):
        page = (
            '<meta content="123|$260|Dec 30, 2026|https://ebay.example/buy?a=1&amp;b=2'
            '|https://ebay.example/ad|https://img.example/x.jpg|vSeeBox V6 Pro" name="vseebox">'
            '<button data-copy-code="FR-123456">Copy</button>'
            '<p>$15 off coupon</p>'
        )

        with patch.object(vc.requests, "get", return_value=FakeResponse(text=page)) as get:
            result = vc._tool_get_vseebox_offer({})

        self.assertIn("vSeeBox V6 Pro", result)
        self.assertIn("$260", result)
        self.assertIn("FR-123456", result)
        self.assertIn("$15", result)
        self.assertIn("/vseebox/coupon/", result)
        get.assert_called_once()

    def test_files_search_and_read_from_github(self):
        folders = {
            "docs/chatbot": [
                {"type": "file", "path": "docs/chatbot/trakt.md", "name": "trakt.md"},
                {"type": "file", "path": "docs/chatbot/logo.png", "name": "logo.png"},
                {"type": "dir", "path": "docs/chatbot/guides", "name": "guides"},
            ],
            "docs/chatbot/guides": [
                {"type": "file", "path": "docs/chatbot/guides/sign-in.md", "name": "sign-in.md"},
            ],
        }
        contents = {
            "docs/chatbot/trakt.md": "# Trakt sync\n\nConnect Trakt under Settings and match your lists.\n",
            "docs/chatbot/guides/sign-in.md": "# Signing in\n\nSign in with email, GitHub, or Google.\n",
        }
        calls = []

        def fake_get(url, headers=None, params=None, timeout=None):
            calls.append((url, headers, params))
            self.assertEqual(headers["Authorization"], "Bearer gh-test")
            self.assertIn("/repos/zebfross/movie-catalog/contents/", url)
            self.assertEqual(params, {"ref": "main"})
            path = url.split("/contents/", 1)[1]
            if path in folders:
                return FakeResponse(folders[path])
            if path in contents:
                encoded = base64.b64encode(contents[path].encode()).decode()
                return FakeResponse(
                    {
                        "type": "file",
                        "path": path,
                        "encoding": "base64",
                        "content": encoded,
                    }
                )
            return FakeResponse({}, status_code=404)

        with patch.dict(
            os.environ,
            {
                "VSEEBOX_GITHUB_DOCS_TOKEN": "gh-test",
                "VSEEBOX_GITHUB_DOCS_REPO": "zebfross/movie-catalog",
                "VSEEBOX_GITHUB_DOCS_PATH": "docs/chatbot",
                "VSEEBOX_GITHUB_DOCS_REF": "main",
                "VSEEBOX_GITHUB_DOCS_TTL": "300",
            },
        ), patch.object(vc.requests, "get", side_effect=fake_get):
            result = json.loads(
                vc._execute_tool("search_files", {"query": "connect Trakt"})
            )
            self.assertEqual(result["returned"], 1)
            self.assertEqual(result["results"][0]["path"], "trakt.md")
            self.assertEqual(result["results"][0]["title"], "Trakt sync")
            self.assertIn("Connect Trakt", result["results"][0]["snippet"])

            # Nested docs are indexed too, and the root prefix is accepted.
            nested = json.loads(
                vc._execute_tool("search_files", {"query": "sign in Google"})
            )
            self.assertEqual(nested["results"][0]["path"], "guides/sign-in.md")

            doc = json.loads(
                vc._execute_tool(
                    "read_file", {"path": "docs/chatbot/guides/sign-in.md"}
                )
            )
            self.assertEqual(doc["title"], "Signing in")
            self.assertIn("GitHub, or Google", doc["content"])

            bad = json.loads(vc._execute_tool("read_file", {"path": "../../README.md"}))
            self.assertIn("error", bad)

        # The second search and the reads came from cache, not GitHub.
        fetch_count = len(calls)
        self.assertLess(fetch_count, 10)
        self.assertIn(
            "search_files", [t["function"]["name"] for t in vc._openai_tools()]
        )
        self.assertIn(
            "read_file", [t["function"]["name"] for t in vc._openai_tools()]
        )

    def test_files_search_requires_token(self):
        with patch.dict(
            os.environ,
            {
                "VSEEBOX_GITHUB_DOCS_TOKEN": "",
                "GITHUB_DOCS_TOKEN": "",
                "VSEEBOX_DOCS_LOCAL_REPO": "",
            },
        ):
            result = json.loads(
                vc._execute_tool("search_files", {"query": "trakt"})
            )
        self.assertIn("not configured", result["error"])

    def test_files_search_from_local_checkout(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs" / "chatbot"
            (docs_dir / "guides").mkdir(parents=True)
            (docs_dir / "live-tv.md").write_text(
                "# Live TV\n\nUse the live TV guide to see what is on.\n"
            )
            (docs_dir / "guides" / "trakt.md").write_text(
                "# Trakt sync\n\nConnect Trakt in Settings.\n"
            )
            (docs_dir / "ignore.png").write_text("not a doc")
            with patch.dict(
                os.environ,
                {
                    "VSEEBOX_DOCS_LOCAL_REPO": tmp,
                    "VSEEBOX_GITHUB_DOCS_PATH": "docs/chatbot",
                    "VSEEBOX_GITHUB_DOCS_TTL": "300",
                },
            ), patch.object(vc.subprocess, "run") as run:
                run.return_value.returncode = 0
                vc._docs_cache.update({"key": None, "expires": 0.0, "files": None})
                result = json.loads(
                    vc._execute_tool("search_files", {"query": "connect Trakt"})
                )
                self.assertEqual(result["results"][0]["path"], "guides/trakt.md")
                doc = json.loads(vc._execute_tool("read_file", {"path": "guides/trakt.md"}))
                self.assertEqual(doc["title"], "Trakt sync")
                # One fetch + one reset on the first load, then cached.
                self.assertEqual(run.call_count, 2)
                vc._execute_tool("search_files", {"query": "live TV"})
                self.assertEqual(run.call_count, 2)

    def test_verified_chat_user_id(self):
        sender = {"identifier": "wovb-user-42"}
        self.assertEqual(
            vc._verified_chat_user_id({"meta": {"hmac_verified": True}}, sender),
            42,
        )
        # Unverified contacts, other identifiers, and garbage are not trusted.
        self.assertIsNone(
            vc._verified_chat_user_id({"meta": {"hmac_verified": False}}, sender)
        )
        self.assertIsNone(
            vc._verified_chat_user_id(
                {"meta": {"hmac_verified": True}}, {"identifier": "42"}
            )
        )
        self.assertIsNone(
            vc._verified_chat_user_id(
                {"meta": {"hmac_verified": True}}, {"identifier": "wovb-user-abc"}
            )
        )

    def test_account_tools_require_signed_in(self):
        for name, args in (
            ("get_my_lists", {}),
            ("add_to_list", {"list_id": 1, "type": "movie", "id": "parasite-2019"}),
            ("remove_from_list", {"list_id": 1, "type": "movie", "id": "parasite-2019"}),
        ):
            result = json.loads(vc._execute_tool(name, args, None))
            self.assertEqual(result["error"], "not_signed_in")

    def test_account_tools_call_site_with_secret_and_user(self):
        calls = []

        def fake_request(method, url, headers=None, timeout=None):
            calls.append((method, url, headers))
            if method == "GET":
                return FakeResponse(
                    {
                        "lists": [
                            {
                                "id": 7,
                                "name": "Watchlist",
                                "count": 0,
                                "items": [],
                                "truncated": False,
                            }
                        ]
                    }
                )
            return FakeResponse({"lists": []})

        with patch.object(vc.requests, "request", side_effect=fake_request):
            lists = json.loads(vc._execute_tool("get_my_lists", {}, 3))
            self.assertEqual(lists["lists"][0]["name"], "Watchlist")
            added = json.loads(
                vc._execute_tool(
                    "add_to_list",
                    {"list_id": 7, "type": "movie", "id": "the-dark-knight-2008"},
                    3,
                )
            )
            self.assertTrue(added["ok"])
            removed = json.loads(
                vc._execute_tool(
                    "remove_from_list",
                    {"list_id": 7, "type": "movie", "id": "293660"},
                    3,
                )
            )
            self.assertTrue(removed["ok"])

        self.assertEqual(
            calls[0][:2],
            ("GET", "https://watchonvseebox.com/api/chat/account/lists"),
        )
        self.assertEqual(
            calls[1][:2],
            (
                "POST",
                "https://watchonvseebox.com/api/chat/account/lists/7/items/movie/the-dark-knight-2008",
            ),
        )
        self.assertEqual(
            calls[2][:2],
            (
                "DELETE",
                "https://watchonvseebox.com/api/chat/account/lists/7/items/movie/293660",
            ),
        )
        for _method, _url, headers in calls:
            self.assertEqual(headers["x-chat-bot-secret"], "site-secret")
            self.assertEqual(headers["x-chat-bot-user"], "3")

    def test_signed_in_webhook_uses_account_tools(self):
        fake = FakeLLM(
            [
                tool_call_response("get_my_lists", "{}"),
                text_response("Your Watchlist is empty."),
            ]
        )
        posted = []
        account_calls = []

        def fake_get(url, params=None, headers=None, timeout=None):
            self.assertTrue(url.endswith("/conversations/55/messages"))
            return FakeResponse({"payload": []})

        def fake_post(url, json=None, headers=None, timeout=None):
            posted.append((url, json, headers))
            return FakeResponse({"id": 1})

        def fake_request(method, url, headers=None, timeout=None):
            account_calls.append((method, url, headers))
            return FakeResponse(
                {"lists": [{"id": 1, "name": "Watchlist", "count": 0, "items": []}]}
            )

        payload = self.payload(
            conversation={
                "id": 55,
                "meta": {"hmac_verified": True, "assignee": None},
                "labels": [],
            },
            sender={"name": "Zed", "identifier": "wovb-user-3"},
        )
        with patch.object(vc, "_llm_chat", side_effect=fake), patch.object(
            vc.requests, "get", side_effect=fake_get
        ), patch.object(vc.requests, "post", side_effect=fake_post), patch.object(
            vc.requests, "request", side_effect=fake_request
        ):
            resp = self.client.post(
                "/vseebox/webhook?secret=s3cret", json=payload
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(account_calls), 1)
        self.assertEqual(account_calls[0][2]["x-chat-bot-user"], "3")
        # The model was told the visitor is signed in.
        self.assertIn(
            "signed in to a watchonvseebox.com account",
            fake.calls[0]["messages"][0]["content"],
        )
        self.assertEqual(len(posted), 1)

    def test_handoff_assigns_agent_and_marks_chat(self):
        fake = FakeLLM(
            [
                tool_call_response(
                    "transfer_to_agent",
                    '{"reason": "visitor asked for a human"}',
                ),
                text_response("I'll get a human team member to help you here."),
            ]
        )
        posted = []

        def fake_get(url, params=None, headers=None, timeout=None):
            self.assertTrue(url.endswith("/conversations/55/messages"))
            return FakeResponse({"payload": []})

        def fake_post(url, json=None, headers=None, timeout=None):
            posted.append((url, json, headers))
            return FakeResponse({"id": 1})

        with patch.object(vc, "_llm_chat", side_effect=fake), patch.object(
            vc.requests, "get", side_effect=fake_get
        ), patch.object(vc.requests, "post", side_effect=fake_post):
            resp = self.client.post(
                "/vseebox/webhook?secret=s3cret", json=self.payload(content="Can I talk to a human?")
            )

        self.assertEqual(resp.status_code, 200)
        self.assertTrue(any(u.endswith("/assignments") for u, _, _ in posted))
        assignment_url, assignment, assignment_headers = next(
            item for item in posted if item[0].endswith("/assignments")
        )
        self.assertEqual(assignment["assignee_id"], 42)
        self.assertEqual(assignment_headers["api-access-token"], "bot-token")
        self.assertTrue(any(u.endswith("/toggle_status") for u, _, _ in posted))
        private_notes = [j for u, j, _ in posted if u.endswith("/messages") and j.get("private")]
        self.assertEqual(len(private_notes), 1)
        self.assertIn("visitor asked for a human", private_notes[0]["content"])
        bot_replies = [
            j for u, j, _ in posted if u.endswith("/messages") and not j.get("private")
        ]
        self.assertEqual(len(bot_replies), 1)


if __name__ == "__main__":
    unittest.main()
