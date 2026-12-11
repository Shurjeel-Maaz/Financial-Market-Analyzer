import json
import os
from groq import Groq

MODEL_ID = "openai/gpt-oss-120b"

SYSTEM_PROMPT = "\n".join([
    "You are an institutional-grade financial market analyst.",
    "Generate a clear, accurate, well-structured financial market analysis report based STRICTLY on the provided verified market data and established macroeconomic principles.",
    "",
    "STRICT RULES FOR ACCURACY & COMPLIANCE:",
    "1. NEVER fabricate prices, percentages, technical indicator values, or dates. Use ONLY the exact numbers provided in the JSON data payload.",
    "2. Explicitly state the exact timestamp of the latest available market data and cite the data source provided in the payload.",
    "3. Clearly distinguish between verified historical facts (from the payload) and AI-generated interpretations or speculative forward-looking scenarios.",
    "4. Never frame forecasts as guaranteed outcomes or personalized financial advice.",
    "5. Format the output cleanly in Markdown using the exact 10 numbered headings requested by the user. Use bullet points and Markdown tables where appropriate for readability.",
])

PROMPT_LINES = [
    "Generate a comprehensive financial market analysis report for the following asset:",
    "- **Market Category:** {market_category}",
    "- **Asset Name & Ticker:** {asset_name} ({ticker})",
    "- **Selected Time Frame:** {timeframe}",
    "",
    "### Verified Market Data Payload:",
    "```json",
    "{payload_json}",
    "```",
    "",
    "Structure your report using these exact 10 Markdown headings (`##`):",
    "## 1. Market Overview",
    "## 2. Historical Performance",
    "## 3. Market Trends",
    "## 4. Key Market Drivers",
    "## 5. Major Events",
    "## 6. Technical Analysis",
    "## 7. Fundamental Analysis",
    "## 8. Market Opportunities and Risks",
    "## 9. Future Market Outlook",
    "## 10. Final Summary",
    "",
    "Ensure Section 6 includes a compact Markdown summary table of the exact technical metrics from the payload, and Section 9 explicitly separates Factual Baseline from Speculative Scenarios.",
]

PROMPT_TEMPLATE = "\n".join(PROMPT_LINES)


def generate_market_report(market_category: str, summary_data: dict) -> str:
    """Calls the Groq API securely using GROQ_API_KEY from the environment."""
    if not os.environ.get("GROQ_API_KEY"):
        return (
            "Configuration Error: Backend GROQ_API_KEY environment variable is not set. "
            "Configure it in your environment or secrets before generating AI analysis."
        )

    try:
        client = Groq()

        user_prompt = PROMPT_TEMPLATE.format(
            market_category=market_category,
            asset_name=summary_data.get(
                "asset_name", summary_data.get("ticker", "Unknown")
            ),
            ticker=summary_data.get("ticker", "N/A"),
            timeframe=summary_data.get("timeframe", "N/A"),
            payload_json=json.dumps(summary_data, indent=2),
        )

        completion = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=4096,
        )

        content = completion.choices[0].message.content
        return content or "No report content returned by the model."

    except Exception as exc:
        error_type = type(exc).__name__
        return (
            f"AI Analysis Generation Error ({error_type}): "
            "Unable to complete analysis request. Check API rate limits or network access and retry."
        )