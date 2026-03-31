"""
DirectExtractAPI - sends files directly to Azure OpenAI, no preprocessing.
"""

import base64
import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncAzureOpenAI

from config import settings
from schemas import ExtractResponse, FieldConfidence

# ── Logging ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── App ─────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Send files (PDF, DOCX, images) directly to Azure OpenAI for extraction. No preprocessing.\n\n"
        "---\n\n"
        "**Available Deployments:**\n"
        "- `AzureAI4.1NextGen` (default) — GPT-4.1 on Azure East US\n\n"
        "**Supported File Types:** PDF, DOCX, PNG, JPG, JPEG, GIF, WEBP, TIFF, BMP\n\n"
        "**Limitations:**\n"
        "- Max file size: 20 MB per request (Azure OpenAI limit)\n"
        "- PDF: up to 100 pages\n"
        "- Only models with vision support (gpt-4o, gpt-4o-mini, gpt-4.1) can process files directly\n"
        "- No OCR or text extraction — the file is sent as-is to the LLM\n"
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mime helpers ────────────────────────────────────────
MIME_MAP = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".bmp": "image/bmp",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def _resolve_mime(filename: str, content_type: Optional[str]) -> str:
    """Get MIME from file extension, fall back to upload content_type."""
    ext = Path(filename).suffix.lower() if filename else ""
    return MIME_MAP.get(ext, content_type or "application/pdf")


# ── Core endpoint ───────────────────────────────────────
@app.post("/extract", response_model=ExtractResponse)
async def extract(
    file: UploadFile = File(..., description="PDF, DOCX, or image file to send to the LLM"),
    user_prompt: str = Form(..., description="Instructions for the LLM on what to extract"),
    system_prompt: Optional[str] = Form(None, description="System prompt for the LLM"),
    model_name: Optional[str] = Form(None, description="Azure OpenAI deployment name. Default: AzureAI4.1NextGen"),
    temperature: float = Form(0.0, ge=0.0, le=2.0, description="LLM temperature"),
):
    """
    Upload a file and send it directly to Azure OpenAI for data extraction.

    **Deployments:** `AzureAI4.1NextGen` (default). Pass a different name in `model_name` if needed.

    **Supported files:** PDF (up to 100 pages), DOCX, PNG, JPG, JPEG, GIF, WEBP, TIFF, BMP

    **Limits:** Max ~20 MB per request. No preprocessing — file is sent raw to the LLM.
    """
    try:
        # ── Read uploaded file and encode to base64 ─────
        file_bytes = await file.read()
        file_b64 = base64.b64encode(file_bytes).decode()
        mime = _resolve_mime(file.filename, file.content_type)
        filename = file.filename or "document"

        # ── Build Azure OpenAI message ──────────────────
        deployment = model_name or settings.AZURE_OPENAI_DEPLOYMENT
        data_url = f"data:{mime};base64,{file_b64}"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Wrap user prompt with confidence scoring instructions
        augmented_prompt = (
            f"{user_prompt}\n\n"
            "IMPORTANT: Return your response as a JSON object with exactly two keys:\n"
            "1. \"extracted_data\" — an object containing the extracted fields.\n"
            "2. \"field_confidence\" — an array where each item has:\n"
            "   - \"field\": the field name\n"
            "   - \"value\": the extracted value\n"
            "   - \"confidence\": a score from 0.0 to 1.0 (1.0 = exact match found in document, "
            "0.8 = high confidence inferred, 0.5 = partial/uncertain, 0.0 = not found)\n"
            "   - \"reasoning\": brief explanation of why this confidence was assigned\n\n"
            "Return ONLY valid JSON, no markdown fences."
        )

        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": filename,
                        "file_data": data_url,
                    },
                },
                {
                    "type": "text",
                    "text": augmented_prompt,
                },
            ],
        })

        # ── Call Azure OpenAI ───────────────────────────
        client = AsyncAzureOpenAI(
            api_key=settings.AZURE_OPENAI_KEY,
            azure_endpoint=settings.AZURE_OPENAI_ENDPOINT,
            api_version=settings.AZURE_OPENAI_API_VERSION,
        )

        response = await client.chat.completions.create(
            model=deployment,
            messages=messages,
            temperature=temperature,
            max_tokens=settings.DEFAULT_MAX_TOKENS,
        )

        raw = response.choices[0].message.content
        parsed = _try_parse_json(raw)

        # Split extracted_data and field_confidence from LLM response
        extracted_data = parsed
        field_confidence = None
        overall_confidence = None

        if isinstance(parsed, dict):
            extracted_data = parsed.get("extracted_data", parsed)
            raw_confidence = parsed.get("field_confidence", None)

            if isinstance(raw_confidence, list):
                field_confidence = [
                    FieldConfidence(
                        field=fc.get("field", ""),
                        value=fc.get("value"),
                        confidence=fc.get("confidence", 0.0),
                        reasoning=fc.get("reasoning"),
                    )
                    for fc in raw_confidence
                    if isinstance(fc, dict)
                ]
                scores = [fc.confidence for fc in field_confidence if fc.confidence is not None]
                if scores:
                    overall_confidence = round(sum(scores) / len(scores), 3)

        return ExtractResponse(
            status="success",
            extracted_data=extracted_data,
            field_confidence=field_confidence,
            overall_confidence=overall_confidence,
            llm_raw_response=raw,
            provider_used="azure_openai",
            model_used=deployment,
        )

    except Exception as e:
        logger.error(f"Extraction failed: {e}", exc_info=True)
        return ExtractResponse(status="error", message=str(e))


# ── JSON parser helper ──────────────────────────────────
def _try_parse_json(text: str):
    text = text.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        return text
