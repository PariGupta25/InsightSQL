"""
Utility functions for configuration, formatting, and LLM communication.
"""

import os
import json
import re
from typing import Optional, Dict, Any
from dotenv import load_dotenv

# Automatically load environment variables from .env
load_dotenv()

def get_env_var(name: str, default: str = "") -> str:
    """Safely retrieves an environment variable."""
    return os.environ.get(name, default).strip()

def has_gemini_api_key() -> bool:
    """Checks if GEMINI_API_KEY is configured and non-empty."""
    key = get_env_var("GEMINI_API_KEY")
    return bool(key and key != "your_gemini_api_key_here")

def format_currency(value: Any) -> str:
    """Formats numeric value as currency."""
    try:
        val = float(value)
        return f"${val:,.2f}"
    except (ValueError, TypeError):
        return str(value)

def format_percentage(value: Any) -> str:
    """Formats numeric value as percentage."""
    try:
        val = float(value)
        return f"{val:.1f}%"
    except (ValueError, TypeError):
        return str(value)

def format_number(value: Any) -> str:
    """Formats numeric value with comma separators."""
    try:
        val = float(value)
        if val.is_integer():
            return f"{int(val):,}"
        return f"{val:,.2f}"
    except (ValueError, TypeError):
        return str(value)

def clean_json_string(text: str) -> str:
    """Removes markdown backticks and extracts pure JSON string."""
    text = text.strip()
    # Match ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    return text

def parse_json_safely(text: str) -> Optional[Dict[str, Any]]:
    """Safely parses a JSON string, stripping markdown fences if present."""
    cleaned = clean_json_string(text)
    try:
        return json.loads(cleaned)
    except Exception:
        # Fallback heuristic: find first { and last }
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start:end+1])
            except Exception:
                pass
        return None

def call_gemini_llm(
    prompt: str,
    system_instruction: Optional[str] = None,
    json_mode: bool = False,
    temperature: float = 0.2
) -> Optional[str]:
    """
    Invokes Google Gemini via the modern google-genai SDK if API key is present.
    Returns the string response or None if unavailable/failed.
    """
    if not has_gemini_api_key():
        return None

    api_key = get_env_var("GEMINI_API_KEY")
    model_name = get_env_var("GEMINI_MODEL", "gemini-2.5-flash")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction
        )
        if json_mode:
            config.response_mime_type = "application/json"

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config
        )
        return response.text
    except Exception as e:
        # Return None on error so deterministic fallback handles it gracefully
        print(f"[Warning] Gemini API call failed: {e}")
        return None
