"""Build the fixed, held-out eval prompt set (100 prompts) and the Dolly prompt pool for training data.

Eval = 67 Dolly prompts (no context; open_qa / general_qa / brainstorming / creative_writing)
     + 30 hand-written chat prompts + 3 multi-turn.
Dolly prompts used in eval are excluded from the training pool written to data/sft/dolly_pool.jsonl.
"""
import random

from datasets import load_dataset

from common import DATA, EVAL_PROMPTS, write_jsonl

HANDWRITTEN = [
    "Hi! How are you doing today?",
    "I'm feeling really stressed about my exams next week. Any advice?",
    "What's your favourite food?",
    "Can you recommend a good movie for a rainy evening?",
    "My best friend forgot my birthday. Should I be upset?",
    "How do I ask my boss for a raise?",
    "Tell me a joke.",
    "What do you think about smartphones?",
    "I just got a new puppy! What should I name him?",
    "How can I get better at waking up early?",
    "What's the meaning of life?",
    "Explain what the internet is.",
    "I can't decide between learning guitar or piano. Help me choose.",
    "Write a short text message to apologise to my sister for being late.",
    "What should I cook for dinner tonight with eggs, spinach and cheese?",
    "Do you believe in love at first sight?",
    "How do I stay motivated when working from home?",
    "Give me three tips for a job interview.",
    "Who are you?",
    "I failed my driving test today.",
    "What's the best way to learn a new language?",
    "Is coffee good or bad for you?",
    "Describe a sunset over the ocean.",
    "Why is the sky blue?",
    "My code keeps crashing and I don't know why. I'm so frustrated.",
    "Can you help me plan a weekend trip to the mountains?",
    "What do you think of social media?",
    "How do I make friends in a new city?",
    "Say something nice to cheer me up.",
    "Goodbye, it was nice talking to you!",
]
MULTI_TURN = [  # (history, final user message)
    ([("user", "I'm thinking of starting a garden."),
      ("assistant", "A noble pursuit! What wouldst thou grow?")],
     "Mostly tomatoes and herbs. When should I plant them?"),
    ([("user", "I had a fight with my roommate."),
      ("assistant", "Alas, what quarrel hath set you at odds?")],
     "She keeps eating my food without asking."),
    ([("user", "Can you help me write a toast for my brother's wedding?"),
      ("assistant", "Gladly! Tell me of thy brother and his bride.")],
     "His name is Tom, he's a firefighter, and his wife Anna is a nurse."),
]

KEEP = {"open_qa", "general_qa", "brainstorming", "creative_writing"}


def main():
    rng = random.Random(1234)
    d = load_dataset("databricks/databricks-dolly-15k", split="train")
    pool = [r for r in d if r["category"] in KEEP and not r["context"].strip()
            and 15 <= len(r["instruction"]) <= 200]
    rng.shuffle(pool)
    eval_dolly, train_pool = pool[:67], pool[67:]

    rows = []
    for r in eval_dolly:
        rows.append({"id": f"dolly-{len(rows)}", "source": "dolly", "category": r["category"],
                     "messages": [{"role": "user", "content": r["instruction"]}]})
    for p in HANDWRITTEN:
        rows.append({"id": f"hw-{len(rows)}", "source": "handwritten", "category": "chat",
                     "messages": [{"role": "user", "content": p}]})
    for hist, last in MULTI_TURN:
        msgs = [{"role": r, "content": c} for r, c in hist] + [{"role": "user", "content": last}]
        rows.append({"id": f"mt-{len(rows)}", "source": "handwritten", "category": "multiturn", "messages": msgs})
    rows = rows[:100] if len(rows) > 100 else rows
    write_jsonl(EVAL_PROMPTS, rows)
    write_jsonl(DATA / "sft" / "dolly_pool.jsonl",
                [{"instruction": r["instruction"], "response": r["response"], "category": r["category"]}
                 for r in train_pool])
    print(f"eval prompts: {len(rows)}  train pool: {len(train_pool)}")


if __name__ == "__main__":
    main()
