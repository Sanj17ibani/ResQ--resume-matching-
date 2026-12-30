#inspects prompt template,token ccost, and verifies GEminiClient offline configuration
"""Interactive Phase 9 demo: prompt templates, cost awareness, and optional live Gemini call."""

from __future__ import annotations

from modules.llm_client import GeminiClient, estimate_cost_usd, load_prompt
from schemas.job import JobExtractionPayload


def main() -> None:
    client = GeminiClient()

    print("=" * 72)
    print("1. GEMINI CLIENT CONFIGURATION & TOKEN COST CHECK")
    print("=" * 72)
    print(f"Configured with live key : {client.is_configured}")
    print(f"Extraction model         : {client.extraction_model}")
    print(f"Reasoning model          : {client.reasoning_model}")

    # Example cost check for a typical ResQ RAG call (1,200 input + 350 output + 150 thinking tokens)
    sample_cost = estimate_cost_usd(
        model_name=client.reasoning_model,
        input_tokens=1200,
        output_tokens=350,
        thought_tokens=150,
    )
    print(
        f"Example paid-tier cost (1,200 in / 500 out+think on {client.reasoning_model}): "
        f"${sample_cost:.6f} USD (Free Tier = $0.00)"
    )

    print("\n" + "=" * 72)
    print("2. REUSABLE PROMPT TEMPLATE PREVIEW (WITH CURLY-BRACE SAFETY)")
    print("=" * 72)
    # Deliberately include Python dict braces `{}` inside job_text to verify safe replacement!
    sample_jd = (
        "Job Title: Applied NLP Engineer\n"
        "Required: Python, RAG, FastAPI (return {'ok': True} endpoints).\n"
        "Preferred: Docker.\n"
        "Experience: 2+ years."
    )
    prompt = load_prompt("job_analysis", job_text=sample_jd)
    print(prompt[:420] + "\n...")

    print("\n" + "=" * 72)
    print("3. OPTIONAL LIVE GEMINI STRUCTURED CALL")
    print("=" * 72)
    if not client.is_configured:
        print(
            "Skipping live API call (placeholder key in .env).\n"
            "To test live Gemini, paste your key from https://aistudio.google.com/apikey into `.env`."
        )
        return

    parsed, meta = client.generate_structured(
        prompt=prompt,
        schema=JobExtractionPayload,
        task="extraction",
    )
    print("Structured JSON Output:")
    print(parsed.model_dump_json(indent=2))
    print("\nCall Metadata:", meta.model_dump(exclude={"text"}))
    print("Session Totals:", client.session_usage.model_dump())


if __name__ == "__main__":
    main()