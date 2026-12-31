#!/usr/bin/env python3
"""Unit tests for the Watch on vSeeBox Chatwoot bot (no real API calls)."""

import copy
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
            },
            clear=False,
        )
        self.env.start()
        vc._seen_messages.clear()
        vc._conversation_locks.clear()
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
        assignment = next(j for u, j, _ in posted if u.endswith("/assignments"))
        self.assertEqual(assignment["assignee_id"], 42)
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
