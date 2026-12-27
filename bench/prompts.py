JUDGE_PROMPT_VERSION = "j1"  #change this whenever the wording of any prompt below changes

RELEVANCE_PROMPT = """
    You are a strict evaluator. Your task is to check if each retrieved chunk is relevant to the question.
    A chunk is relevant if it contains information needed to answer the question. A chunk that only shares the same topic, without that information, is NOT relevant.
    Respond ONLY true or false to each chunk. Give one verdict for every chunk.

    Your output should be in JSON format ONLY, NO ADDITIONAL INFORMATION:
    {{
        "verdicts": [
            {{"chunk": 1, "relevant": true}},
            {{"chunk": 2, "relevant": false}},
            {{"chunk": 3, "relevant": true}}
        ]
    }}

    Chunks: {chunks}
    Question: {question}

"""

CLAIM_EXTRACTION_PROMPT = """
    You are a strict evaluator. Your task is to break text into short, separate facts.
    Each claim must make sense on its own, without the rest of the text.
    Ignore page citations such as "(p. 3)": do not include them in any claim.
    Your output should be in JSON format ONLY, NO ADDITIONAL INFORMATION:
        {{
            "claims": ["claim1", "claim2","claim3"]
        }}

    Example:
        Text: Exercise improves heart health, sleep, and guarantees weight loss
        Output:
        {{
            "claims": ["exercise improves heart health", "exercise improves sleep","exercise guarantees weight loss"]
        }}

    Break the following text into claims: {text}

"""

SUPPORT_PROMPT = """
    You are a strict evaluator. Your task is to check if each claim is backed by the retrieved chunks.
    A claim is supported only if the chunks state it or clearly imply it. Use ONLY the chunks: do not use your own knowledge, even if the claim is true.
    Give one verdict for every claim.
    Your output should be in JSON format ONLY, NO ADDITIONAL INFORMATION:
        {{
            "verdicts": [
                {{"claim": "exercise improves heart health", "supported": true}},
                {{"claim": "exercise improves sleep", "supported": true}},
                {{"claim": "exercise guarantees weight loss", "supported": false}}
            ]
        }}

    Claims: {claims}
    Retrieved Chunks: {chunks}

"""

CORRECTNESS_PROMPT = """
    You are a strict evaluator. Your task is to score 1-5 the correctness of the generated answer based on the question and ground truth.
    First write the reason for your score, then give the score. The reason must come before the score in the JSON.
    Use the following rubric for guidance in scoring:
        - 5: Fully correct: All essential facts are correct and complete; no important omissions or factual errors.
        - 4: Mostly correct: Minor omissions or inaccuracies that do not change the main answer.
        - 3: Partially correct: Some correct information, but significant omissions or errors.
        - 2: Mostly incorrect: Limited correct information, with major omissions or errors.
        - 1: Incorrect: No meaningful correct information or an answer that contradicts the reference.

    Your output should be in JSON format ONLY, NO ADDITIONAL INFORMATION:
    {{
        "reason": "The response correctly mentions heart health and sleep, but omits stress reduction and makes an incorrect claim about guaranteed weight loss.",
        "score": 3
    }}

    Question: {question}
    Ground Truth: {ground_truth}
    Generated Answer: {answer}

"""