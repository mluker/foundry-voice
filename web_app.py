# -------------------------------------------------------------------------
# Web Chat App for Azure VoiceLive Agent
# -------------------------------------------------------------------------
from __future__ import annotations

import os
import re
import asyncio
import base64
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from azure.identity.aio import AzureCliCredential, DefaultAzureCredential

from azure.ai.voicelive.aio import connect
from azure.ai.voicelive.models import (
    AudioEchoCancellation,
    AudioNoiseReduction,
    AzureStandardVoice,
    InputAudioFormat,
    InputTextContentPart,
    Modality,
    OutputAudioFormat,
    RequestSession,
    ServerEventType,
    ServerVad,
    UserMessageItem,
)
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from agent import strip_citations

if TYPE_CHECKING:
    from azure.ai.voicelive.aio import VoiceLiveConnection

# ---- Configuration ----
os.chdir(os.path.dirname(os.path.abspath(__file__)))
load_dotenv("./.env", override=True)

ENDPOINT = os.environ.get("AZURE_VOICELIVE_ENDPOINT", "")
AGENT_NAME = os.environ.get("AZURE_VOICELIVE_AGENT_NAME", "")
PROJECT_NAME = os.environ.get("AZURE_VOICELIVE_PROJECT_NAME", "")
VOICE = os.environ.get("AZURE_VOICELIVE_VOICE", "en-US-Ava:DragonHDLatestNeural")

# ---- Logging ----
if not os.path.exists("logs"):
    os.makedirs("logs")

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
logfilename = f"{timestamp}_web_conversation.log"

logging.basicConfig(
    filename=f"logs/{timestamp}_web_voicelive.log",
    filemode="w",
    format="%(asctime)s:%(name)s:%(levelname)s:%(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logging.getLogger().addHandler(console_handler)

# ---- FastAPI App ----
app = FastAPI(title="Voice Agent Chat")

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(static_dir / "index.html"))


async def write_conversation_log(message: str) -> None:
    def _write():
        with open(f"logs/{logfilename}", "a", encoding="utf-8") as f:
            f.write(message + "\n")
    await asyncio.to_thread(_write)


class WebVoiceSession:
    """Bridges a browser WebSocket to Azure VoiceLive."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.connection: Optional["VoiceLiveConnection"] = None
        self._active_response = False
        self._response_api_done = False
        self._running = False
        self._pending_tool_calls: list[dict] = []
        self._pending_tool_outputs: list[dict] = []
        self._pending_annotations: list[dict] = []

    async def run(self):
        """Main session lifecycle."""
        self._running = True
        credential = AzureCliCredential()

        try:
            agent_access_token = (
                await DefaultAzureCredential().get_token("https://ai.azure.com/.default")
            ).token

            async with connect(
                endpoint=ENDPOINT,
                credential=credential,
                query={
                    "agent-name": AGENT_NAME,
                    "agent-project-name": PROJECT_NAME,
                    "agent-access-token": agent_access_token,
                },
            ) as connection:
                self.connection = connection
                await self._setup_session()
                await asyncio.gather(
                    self._listen_voicelive(),
                    self._listen_browser(),
                )
        except WebSocketDisconnect:
            logger.info("Browser disconnected")
        except Exception:
            logger.exception("Session error")
            try:
                await self._send_event("error", {"message": "Session error occurred"})
            except Exception:
                pass
        finally:
            self._running = False

    async def _setup_session(self):
        """Configure the VoiceLive session."""
        voice_config = AzureStandardVoice(name=VOICE) if "-" in VOICE else VOICE

        session_config = RequestSession(
            modalities=[Modality.TEXT, Modality.AUDIO],
            voice=voice_config,
            input_audio_format=InputAudioFormat.PCM16,
            output_audio_format=OutputAudioFormat.PCM16,
            turn_detection=ServerVad(
                threshold=0.5,
                prefix_padding_ms=300,
                silence_duration_ms=500,
            ),
            input_audio_echo_cancellation=AudioEchoCancellation(),
            input_audio_noise_reduction=AudioNoiseReduction(
                type="azure_deep_noise_suppression"
            ),
        )

        assert self.connection is not None
        await self.connection.session.update(session=session_config)

    async def _listen_browser(self):
        """Receive audio and text messages from the browser WebSocket."""
        try:
            while self._running:
                raw = await self.ws.receive()
                if raw.get("type") == "websocket.disconnect":
                    break

                # Binary data = raw PCM16 audio
                if "bytes" in raw and raw["bytes"]:
                    audio_b64 = base64.b64encode(raw["bytes"]).decode("utf-8")
                    if self.connection:
                        await self.connection.input_audio_buffer.append(audio=audio_b64)

                # Text data = JSON control messages
                elif "text" in raw and raw["text"]:
                    msg = json.loads(raw["text"])
                    msg_type = msg.get("type", "")

                    if msg_type == "chat_message":
                        text = msg.get("text", "").strip()
                        if text and self.connection:
                            await write_conversation_log(f"User (text):\t{text}")
                            await self._send_event("user_transcript", {"text": text})
                            await self.connection.conversation.item.create(
                                item=UserMessageItem(
                                    content=[InputTextContentPart(text=text)],
                                )
                            )
                            await self.connection.response.create()

                    elif msg_type == "stop":
                        self._running = False
                        break

        except WebSocketDisconnect:
            self._running = False
        except Exception:
            logger.exception("Error listening to browser")
            self._running = False

    async def _listen_voicelive(self):
        """Process events from VoiceLive and forward to browser."""
        try:
            assert self.connection is not None
            async for event in self.connection:
                if not self._running:
                    break
                await self._handle_event(event)
        except Exception:
            logger.exception("Error processing VoiceLive events")
            self._running = False

    # ---- Citation stripping patterns ----
    _CITATION_PATTERNS = [
        re.compile(r'\u3010[^\u3011]*\u2020([^\u3011]*)\u3011'),
        re.compile(r'\[(?:doc\d+|source:\s*[^\]]+)\]', re.IGNORECASE),
    ]

    _MD_LINK_PATTERN = re.compile(r'\[([^\]]+)\]\((https?://[^)]+)\)')
    _URL_PATTERN = re.compile(r'(?<!\()\b(https?://[^\s)\]]+)')

    @staticmethod
    def _extract_citations(text: str) -> list[str]:
        """Extract citation/source references from response text."""
        citations = []
        for pattern in WebVoiceSession._CITATION_PATTERNS:
            for match in pattern.finditer(text):
                citation = match.group(0)
                if citation not in citations:
                    citations.append(citation)
        return citations

    @staticmethod
    def _extract_sources(text: str) -> list[dict]:
        """Extract source URLs and file references from response text."""
        sources = []
        seen_urls: set[str] = set()

        for match in WebVoiceSession._MD_LINK_PATTERN.finditer(text):
            link_text, url = match.group(1), match.group(2)
            if url not in seen_urls:
                seen_urls.add(url)
                title = link_text if link_text != url else WebVoiceSession._url_to_title(url)
                sources.append({"title": title, "url": url, "type": "link"})

        for match in WebVoiceSession._URL_PATTERN.finditer(text):
            url = match.group(1)
            if url not in seen_urls:
                seen_urls.add(url)
                sources.append({"title": WebVoiceSession._url_to_title(url), "url": url, "type": "url"})

        return sources

    @staticmethod
    def _url_to_title(url: str) -> str:
        """Convert a URL to a human-readable title."""
        from urllib.parse import urlparse, unquote
        parsed = urlparse(url)
        path = unquote(parsed.path)
        if path and path != '/':
            filename = path.rstrip('/').split('/')[-1]
            if filename:
                return filename
        return parsed.netloc or url

    @staticmethod
    def _extract_sources_from_tool_output(output: str) -> list[dict]:
        """Extract source references from tool output JSON."""
        sources = []
        try:
            data = json.loads(output)
            items = []
            if isinstance(data, list):
                items = data
            elif isinstance(data, dict):
                for key in ('results', 'documents', 'data', 'items', 'value', 'chunks'):
                    if key in data and isinstance(data[key], list):
                        items = data[key]
                        break
                if not items:
                    items = [data]

            for item in items[:10]:
                if not isinstance(item, dict):
                    continue
                source: dict = {}
                for key in ('title', 'filename', 'file_name', 'name', 'document_name', 'source'):
                    if key in item and isinstance(item[key], str) and item[key]:
                        source['title'] = item[key]
                        break
                for key in ('url', 'file_url', 'source_url', 'link', 'filepath'):
                    if key in item and isinstance(item[key], str) and item[key]:
                        source['url'] = item[key]
                        break
                for key in ('snippet', 'content', 'text', 'chunk', 'passage', 'excerpt'):
                    if key in item and isinstance(item[key], str) and item[key]:
                        source['snippet'] = item[key][:200]
                        break
                if source:
                    source['type'] = 'tool_result'
                    sources.append(source)
        except (json.JSONDecodeError, TypeError, KeyError):
            pass
        return sources

    def _reset_pending_sources(self):
        self._pending_tool_calls = []
        self._pending_tool_outputs = []
        self._pending_annotations = []

    def _get_accumulated_sources(self) -> list[dict]:
        sources = []
        for tc in self._pending_tool_calls:
            sources.append({
                "type": "tool_call",
                "title": tc.get("name", "Tool"),
                "arguments": tc.get("arguments", ""),
            })
        for to in self._pending_tool_outputs:
            sources.extend(self._extract_sources_from_tool_output(to.get("output", "")))
        for ann in self._pending_annotations:
            sources.append(ann)
        return sources

    async def _handle_event(self, event):
        """Handle a VoiceLive event and relay to the browser."""
        conn = self.connection
        assert conn is not None

        if event.type == ServerEventType.SESSION_UPDATED:
            logger.info("Session ready: %s", event.session.id)
            await write_conversation_log(f"SessionID: {event.session.id}")
            await self._send_event("session_ready", {
                "session_id": event.session.id,
                "model": str(event.session.model) if event.session.model else "",
                "voice": str(event.session.voice) if event.session.voice else "",
            })
            try:
                await conn.response.create()
            except Exception:
                logger.exception("Failed to send proactive greeting")

        elif event.type == ServerEventType.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED:
            transcript = event.get("transcript", "")
            await write_conversation_log(f"User Input:\t{transcript}")
            await self._send_event("user_transcript", {"text": transcript})

        elif event.type == ServerEventType.RESPONSE_TEXT_DONE:
            raw_text = event.get("text", "")
            await write_conversation_log(f"Agent Text:\t{raw_text}")
            citations = self._extract_citations(raw_text)
            all_sources = self._extract_sources(raw_text) + self._get_accumulated_sources()
            clean_text = strip_citations(raw_text)
            await self._send_event("agent_text", {
                "text": clean_text,
                "citations": citations,
                "sources": all_sources,
            })

        elif event.type == ServerEventType.RESPONSE_AUDIO_TRANSCRIPT_DONE:
            raw_transcript = event.get("transcript", "")
            await write_conversation_log(f"Agent Audio:\t{raw_transcript}")
            citations = self._extract_citations(raw_transcript)
            all_sources = self._extract_sources(raw_transcript) + self._get_accumulated_sources()
            clean_transcript = strip_citations(raw_transcript)
            await self._send_event("agent_transcript", {
                "text": clean_transcript,
                "citations": citations,
                "sources": all_sources,
            })

        elif event.type == ServerEventType.INPUT_AUDIO_BUFFER_SPEECH_STARTED:
            await self._send_event("speech_started", {})
            if self._active_response and not self._response_api_done:
                try:
                    await conn.response.cancel()
                except Exception as e:
                    if "no active response" not in str(e).lower():
                        logger.warning("Cancel failed: %s", e)

        elif event.type == ServerEventType.INPUT_AUDIO_BUFFER_SPEECH_STOPPED:
            await self._send_event("speech_stopped", {})

        elif event.type == ServerEventType.RESPONSE_CREATED:
            self._active_response = True
            self._response_api_done = False
            self._reset_pending_sources()
            await self._send_event("response_started", {})

        elif event.type == ServerEventType.RESPONSE_AUDIO_DELTA:
            if event.delta:
                try:
                    await self.ws.send_bytes(event.delta)
                except Exception:
                    logger.exception("Failed to send audio to browser")

        elif event.type == ServerEventType.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE:
            tool_name = getattr(event, "name", "") or event.get("name", "")
            tool_args = getattr(event, "arguments", "") or event.get("arguments", "")
            call_id = getattr(event, "call_id", "") or event.get("call_id", "")
            await write_conversation_log(f"Tool Call:\t{tool_name}({tool_args})")
            self._pending_tool_calls.append({"name": tool_name, "arguments": tool_args, "call_id": call_id})
            await self._send_event("tool_call", {
                "name": tool_name,
                "arguments": tool_args,
                "call_id": call_id,
            })

        elif event.type == ServerEventType.RESPONSE_OUTPUT_ITEM_ADDED:
            item = getattr(event, "item", None)
            if item and getattr(item, "type", None) == "function_call":
                await self._send_event("tool_call", {
                    "name": getattr(item, "name", "") or "",
                    "arguments": "",
                    "call_id": getattr(item, "call_id", "") or "",
                })

        elif event.type == ServerEventType.RESPONSE_OUTPUT_ITEM_DONE:
            item = getattr(event, "item", None)
            if item:
                item_type = getattr(item, "type", None)
                if item_type == "function_call":
                    await self._send_event("tool_call", {
                        "name": getattr(item, "name", "") or "",
                        "arguments": getattr(item, "arguments", "") or "",
                        "call_id": getattr(item, "call_id", "") or "",
                    })
                elif item_type == "function_call_output":
                    output = getattr(item, "output", "") or ""
                    call_id = getattr(item, "call_id", "") or ""
                    await write_conversation_log(f"Tool Output:\t{output[:500]}")
                    self._pending_tool_outputs.append({"call_id": call_id, "output": output})
                    await self._send_event("tool_output", {"call_id": call_id, "output": output})

        elif event.type == ServerEventType.CONVERSATION_ITEM_CREATED:
            item = event.item
            item_type = getattr(item, "type", None) or (item.get("type") if hasattr(item, "get") else None)
            if item_type == "function_call_output":
                output = getattr(item, "output", "") or ""
                call_id = getattr(item, "call_id", "") or ""
                await write_conversation_log(f"Tool Output:\t{output[:500]}")
                self._pending_tool_outputs.append({"call_id": call_id, "output": output})
                await self._send_event("tool_output", {"call_id": call_id, "output": output})

        elif event.type == ServerEventType.RESPONSE_AUDIO_DONE:
            await self._send_event("response_audio_done", {})

        elif event.type == ServerEventType.RESPONSE_DONE:
            self._active_response = False
            self._response_api_done = True

            response = getattr(event, "response", None)
            tool_names_used = []
            if response:
                for item in getattr(response, "output", None) or []:
                    item_type = getattr(item, "type", None)
                    if item_type == "function_call":
                        fn_name = getattr(item, "name", "") or ""
                        fn_args = getattr(item, "arguments", "") or ""
                        call_id = getattr(item, "call_id", "") or ""
                        tool_names_used.append(fn_name)
                        await write_conversation_log(f"Tool Call:\t{fn_name}({fn_args})")
                        await self._send_event("tool_call", {
                            "name": fn_name, "arguments": fn_args, "call_id": call_id,
                        })
                    elif item_type == "function_call_output":
                        output = getattr(item, "output", "") or ""
                        call_id = getattr(item, "call_id", "") or ""
                        await write_conversation_log(f"Tool Output:\t{output[:500]}")
                        await self._send_event("tool_output", {"call_id": call_id, "output": output})
                    elif item_type == "message":
                        for part in getattr(item, "content", None) or []:
                            for ann in getattr(part, "annotations", None) or []:
                                ann_type = getattr(ann, "type", "")
                                source_text = ""
                                for attr in ("filename", "file_id", "url", "text"):
                                    if hasattr(ann, attr):
                                        source_text = getattr(ann, attr, "")
                                        break
                                if ann_type or source_text:
                                    self._pending_annotations.append({
                                        "type": "annotation",
                                        "title": str(source_text) or str(ann_type),
                                        "annotation_type": str(ann_type),
                                    })

            await self._send_event("response_done", {
                "tools_used": tool_names_used,
                "sources": self._get_accumulated_sources(),
            })

        elif event.type == ServerEventType.ERROR:
            msg = event.error.message
            if "Cancellation failed: no active response" not in msg:
                logger.error("VoiceLive error: %s", msg)
                await self._send_event("error", {"message": msg})

    async def _send_event(self, event_type: str, data: dict):
        """Send a JSON event to the browser."""
        try:
            await self.ws.send_text(json.dumps({"type": event_type, **data}))
        except Exception:
            logger.exception("Failed to send event to browser")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    session = WebVoiceSession(ws)
    await session.run()


if __name__ == "__main__":
    print("=" * 60)
    print("  Voice Agent Web Chat")
    print("  Open http://localhost:8765 in your browser")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
