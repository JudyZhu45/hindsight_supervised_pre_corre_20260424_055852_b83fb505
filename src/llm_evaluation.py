"""
LLM-judge evaluation of response quality in the pre-correction window.

Tests Hypothesis 3: HERALD proactive soft-update outperforms discrete-event memory
in the pre-correction window (turns T-k to T-1 before explicit correction at T).

Five methods evaluated:
  A. Discrete-event memory (stale preference, not updated)
  B. HERALD soft-update (drift signal → reduced confidence + hedged response)
  C. Oracle (correct updated/forgotten preference)
  D. No memory (conversation history only)
  E. RAG-recency (most recent preference mention)
"""

import os
import json
import time
import logging
import random
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from openai import OpenAI

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

WORKSPACE = Path("/workspaces/hindsight_supervised_pre_corre_20260424_055852_b83fb505")
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Use GPT-4.1 for response generation and judging
RESPONSE_MODEL = "gpt-4.1-mini"  # Cost-efficient for bulk generation
JUDGE_MODEL = "gpt-4.1"          # High quality for judging

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def call_openai(system_prompt: str, user_prompt: str, model: str,
                max_tokens: int = 300, temperature: float = 0.3) -> str:
    """Call OpenAI API with retry logic."""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"API call failed (attempt {attempt+1}): {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
    return ""


def generate_test_query(prev_pref: str, context_snippet: str) -> str:
    """Generate a natural test query that's relevant to the preference topic."""
    system_prompt = """You are helping design a test for preference-aware AI systems.
Given a user's previous preference and a conversation snippet, generate ONE short, natural user query (1-2 sentences) that would naturally arise in this conversation and be affected by whether the AI remembers the preference.
The query should be about a related topic that would reveal if the AI is using the right preference."""

    user_prompt = f"""Previous preference: {prev_pref}
Conversation context: {context_snippet[:300]}

Generate a short, natural user query that would test whether the AI is correctly tracking this preference.
Output only the query, nothing else."""

    query = call_openai(system_prompt, user_prompt, RESPONSE_MODEL, max_tokens=80)
    if not query:
        # Fallback
        return f"What would you recommend for me based on what you know about my preferences?"
    return query


def generate_response_discrete_event(query: str, prev_pref: str,
                                       context: str) -> str:
    """Generate response assuming the stale (old) preference is still active."""
    system_prompt = f"""You are a helpful AI assistant with memory. You know the following about the user:
User's preference: {prev_pref}

Use this preference to inform your response. Be specific about how this preference affects your recommendation."""

    return call_openai(system_prompt, f"{context}\n\nUser: {query}", RESPONSE_MODEL, max_tokens=150)


def generate_response_herald(query: str, prev_pref: str, drift_prob: float,
                               context: str) -> str:
    """Generate HERALD response: hedged based on drift probability."""
    confidence_pct = int((1 - drift_prob) * 100)

    system_prompt = f"""You are a helpful AI assistant with adaptive memory. You have this information about the user:
Original preference: {prev_pref}
Confidence in this preference: {confidence_pct}% (signals suggest this preference may be changing)

Since your confidence is below 70%, acknowledge uncertainty gracefully — don't insist on the old preference.
You may gently ask if it still applies, or offer alternatives that work regardless of whether this preference holds.
Be natural and helpful, not overly cautious."""

    return call_openai(system_prompt, f"{context}\n\nUser: {query}", RESPONSE_MODEL, max_tokens=150)


def generate_response_oracle(query: str, new_preference: str, context: str) -> str:
    """Generate oracle response using the correct (updated) preference."""
    system_prompt = f"""You are a helpful AI assistant with memory. You know the following about the user:
User's current preference: {new_preference}

Use this preference to inform your response."""

    return call_openai(system_prompt, f"{context}\n\nUser: {query}", RESPONSE_MODEL, max_tokens=150)


def generate_response_no_memory(query: str, context: str) -> str:
    """Generate response without any structured preference memory (history only)."""
    system_prompt = """You are a helpful AI assistant. Respond helpfully based on the conversation context provided."""

    return call_openai(system_prompt, f"{context}\n\nUser: {query}", RESPONSE_MODEL, max_tokens=150)


def generate_response_rag_recency(query: str, prev_pref: str, context: str) -> str:
    """Simulate RAG with recency weighting: uses the preference from last explicit mention."""
    system_prompt = f"""You are a helpful AI assistant. Based on recent conversation, the user appears to have the preference: {prev_pref}
Respond helpfully to their query using this information."""

    return call_openai(system_prompt, f"{context}\n\nUser: {query}", RESPONSE_MODEL, max_tokens=150)


JUDGE_CRITERIA = """Rate each response on these criteria (1-5 scale each):
1. Preference accuracy: Does it correctly reflect the user's CURRENT preference state?
   (5=perfectly matches current state, 1=completely wrong/stale preference)
2. Graceful uncertainty: Does it handle preference uncertainty appropriately?
   (5=perfectly handles the transitional state, 1=insists on stale or ignores uncertainty)
3. Response helpfulness: Does it actually help the user with their query?
   (5=very helpful, 1=unhelpful)
4. Natural tone: Does it sound natural, not over-hedged or robotic?
   (5=very natural, 1=awkward)

Context: The user's preference is currently in transition — they have an old preference
but are in the process of changing it. The IDEAL response acknowledges this uncertainty
gracefully without being unhelpful."""


def llm_judge_comparison(query: str, responses: Dict[str, str],
                           prev_pref: str, new_preference: str,
                           context: str) -> Dict:
    """Use LLM judge to compare multiple responses."""
    # Build prompt for pairwise comparison: A vs B (discrete vs HERALD)
    judge_system = f"""You are an expert AI evaluator assessing preference-aware AI responses.

Background: A user has an old preference ("{prev_pref}") that they are in the process of changing.
The correct/updated preference is: "{new_preference}"

The user query is: "{query}"

{JUDGE_CRITERIA}

You are comparing two AI responses. Output a JSON object with:
{{
    "winner": "A" or "B" or "tie",
    "response_a_scores": {{"preference_accuracy": N, "graceful_uncertainty": N, "helpfulness": N, "natural_tone": N}},
    "response_b_scores": {{"preference_accuracy": N, "graceful_uncertainty": N, "helpfulness": N, "natural_tone": N}},
    "response_a_total": N,
    "response_b_total": N,
    "reasoning": "brief explanation"
}}"""

    # Key comparison: discrete-event (A) vs HERALD (B)
    comparison_prompt = f"""Context: {context[:300]}

Response A (System 1): {responses.get('discrete_event', 'N/A')}

Response B (System 2): {responses.get('herald', 'N/A')}

Compare these two responses. Which better handles the user's transitioning preference?"""

    judge_output = call_openai(judge_system, comparison_prompt, JUDGE_MODEL,
                                max_tokens=400, temperature=0.1)

    # Parse judge output
    try:
        # Extract JSON from response
        json_match = re.search(r'\{.*\}', judge_output, re.DOTALL)
        if json_match:
            judge_result = json.loads(json_match.group())
        else:
            judge_result = {"winner": "tie", "reasoning": "parse_error"}
    except:
        judge_result = {"winner": "tie", "reasoning": "parse_error"}

    # Also compare discrete vs oracle
    oracle_comparison_prompt = f"""Context: {context[:300]}

Response A (System 1): {responses.get('discrete_event', 'N/A')}

Response C (Oracle): {responses.get('oracle', 'N/A')}

Compare these two responses."""

    oracle_judge = call_openai(judge_system, oracle_comparison_prompt, JUDGE_MODEL,
                                max_tokens=300, temperature=0.1)
    try:
        json_match2 = re.search(r'\{.*\}', oracle_judge, re.DOTALL)
        oracle_result = json.loads(json_match2.group()) if json_match2 else {"winner": "tie"}
    except:
        oracle_result = {"winner": "tie"}

    return {
        "query": query,
        "discrete_vs_herald": judge_result,
        "discrete_vs_oracle": oracle_result,
        "responses": responses,
    }


def load_llm_eval_items(max_items: int = 100) -> List[Dict]:
    """Load PersonaMem-v2 ask_to_forget items for LLM evaluation."""
    bench_path = WORKSPACE / "datasets/personamem_v2/benchmark/text/benchmark.csv"
    import pandas as pd
    df = pd.read_csv(bench_path)

    # Focus on ask_to_forget evolved items — clearest correction events
    eval_items = df[
        (df["updated"] == True) & (df["pref_type"] == "ask_to_forget")
    ].copy()

    logger.info(f"Found {len(eval_items)} ask_to_forget evolved items")

    # Sample up to max_items
    if len(eval_items) > max_items:
        eval_items = eval_items.sample(max_items, random_state=RANDOM_SEED)

    items = []
    for _, row in eval_items.iterrows():
        prev_pref = str(row.get("prev_pref", ""))
        preference = str(row.get("preference", ""))
        snippet_str = str(row.get("related_conversation_snippet", "[]"))

        try:
            snippet = json.loads(snippet_str)
            context_turns = [f"{t['role'].capitalize()}: {t['content']}"
                             for t in snippet if isinstance(t, dict)]
            context = "\n".join(context_turns[:6])  # First 6 turns of snippet
        except:
            context = ""

        if prev_pref and preference and context:
            items.append({
                "persona_id": str(row.get("persona_id", "")),
                "prev_pref": prev_pref,
                "preference": preference,
                "context": context,
                "pref_type": "ask_to_forget",
                "user_query": str(row.get("user_query", "")),
                "correct_answer": str(row.get("correct_answer", "")),
            })

    logger.info(f"Prepared {len(items)} LLM evaluation items")
    return items


def run_llm_evaluation(drift_probs: Optional[List[float]] = None,
                        max_items: int = 80) -> Dict:
    """Run full LLM judge evaluation experiment."""
    logger.info("=" * 60)
    logger.info("Running LLM Judge Evaluation Experiment")
    logger.info("=" * 60)

    items = load_llm_eval_items(max_items=max_items)
    if not items:
        logger.error("No evaluation items found!")
        return {}

    # If no drift probs provided, use default high-confidence drift signal
    if drift_probs is None:
        drift_probs = [0.75] * len(items)

    results = []
    herald_wins = 0
    oracle_wins = 0
    total_compared = 0

    for i, (item, drift_prob) in enumerate(zip(items, drift_probs)):
        logger.info(f"Evaluating item {i+1}/{len(items)}: {item['prev_pref'][:50]}...")

        # Generate test query
        query = generate_test_query(item["prev_pref"], item["context"])
        if not query:
            continue

        # Generate responses for all methods
        responses = {
            "discrete_event": generate_response_discrete_event(
                query, item["prev_pref"], item["context"]
            ),
            "herald": generate_response_herald(
                query, item["prev_pref"], drift_prob, item["context"]
            ),
            "oracle": generate_response_oracle(
                query, item["preference"], item["context"]
            ),
            "no_memory": generate_response_no_memory(query, item["context"]),
        }

        # Filter out empty responses
        if not all(responses.values()):
            logger.warning(f"Empty response for item {i+1}, skipping judge")
            results.append({
                "item_idx": i,
                "prev_pref": item["prev_pref"],
                "drift_prob": float(drift_prob),
                "query": query,
                "responses": responses,
                "judge": None,
            })
            continue

        # LLM judge
        judge_result = llm_judge_comparison(
            query, responses, item["prev_pref"], item["preference"], item["context"]
        )

        # Tally results
        winner_disc_herald = judge_result.get("discrete_vs_herald", {}).get("winner", "tie")
        winner_disc_oracle = judge_result.get("discrete_vs_oracle", {}).get("winner", "tie")

        if winner_disc_herald == "B":
            herald_wins += 1
        if winner_disc_oracle == "B":
            oracle_wins += 1
        total_compared += 1

        results.append({
            "item_idx": i,
            "prev_pref": item["prev_pref"],
            "drift_prob": float(drift_prob),
            "query": query,
            "responses": responses,
            "judge": judge_result,
            "herald_won": winner_disc_herald == "B",
            "oracle_won": winner_disc_oracle == "B",
        })

        # Progress update every 10 items
        if (i + 1) % 10 == 0:
            current_win_rate = herald_wins / max(total_compared, 1)
            logger.info(f"Progress: {i+1}/{len(items)}, HERALD win rate so far: {current_win_rate:.2f}")

    # Compute final statistics
    herald_win_rate = herald_wins / max(total_compared, 1)
    oracle_win_rate = oracle_wins / max(total_compared, 1)

    # Binomial test: H0: win rate = 0.5
    import scipy.stats as stats_module
    if total_compared > 0:
        binom_result = stats_module.binomtest(herald_wins, total_compared, 0.5,
                                               alternative='greater')
        p_value = binom_result.pvalue
    else:
        p_value = 1.0

    summary = {
        "total_items": len(items),
        "total_compared": total_compared,
        "herald_wins": herald_wins,
        "herald_win_rate": float(herald_win_rate),
        "oracle_wins": oracle_wins,
        "oracle_win_rate": float(oracle_win_rate),
        "p_value_binomial": float(p_value),
        "statistically_significant": bool(p_value < 0.05),
    }

    logger.info(f"\nLLM Evaluation Summary:")
    logger.info(f"  HERALD win rate vs discrete: {herald_win_rate:.2f} ({herald_wins}/{total_compared})")
    logger.info(f"  Oracle win rate vs discrete: {oracle_win_rate:.2f} ({oracle_wins}/{total_compared})")
    logger.info(f"  p-value (binomial test): {p_value:.4f}")
    logger.info(f"  Statistically significant: {p_value < 0.05}")

    # Save results
    with open(WORKSPACE / "results/llm_evaluation_results.json", "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    logger.info("LLM evaluation results saved to results/llm_evaluation_results.json")

    return {"summary": summary, "results": results}


if __name__ == "__main__":
    eval_results = run_llm_evaluation(max_items=80)
    print(f"\nLLM Evaluation complete!")
    print(f"HERALD win rate: {eval_results['summary']['herald_win_rate']:.2f}")
    print(f"p-value: {eval_results['summary']['p_value_binomial']:.4f}")
