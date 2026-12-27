"""
Prompts:
- Chunk relevancy for context_precision@k
    Output has to be: 
    {
    "verdicts": [
        {"chunk": 1, "relevant": true}, 
        {"chunk": 2, "relevant": false},
        {"chunk": 3, "relevant": true}
    ]
    }
was each retreived chunk usefule for answering the question?
needs: question & chunks
retruns ChunkRelevance

needed for context_recall & Faithfulness
- Break the the text into claims:
    {
    "claims": ["exercise improves heart health", "exercise improves sleep","exercise guarantees weight loss"]
    }
split each test into short, seperate facts. 
returns Claims


- are the claims supported by the retreived chunks
    {
    "verdicts": [
        {"claim": "exercise improves heart health", "supported": true},
        {"claim": "exercise improves sleep", "supported": true},
        {"claim": "exercise guarantees weight loss", "supported": false}
    ]
    }
is each claim backend by the retrieved chunks?
needs: claims, chunks
returns ClaimSupport


answer correctness:
{
 "score": 3,
 "reason": "The response correctly mentions heart health and sleep, but omits stress reduction and makes an incorrect claim about guaranteed weight loss."
}

how close is the app's answer to the reference answer?
needs: question, reference answer(ground truth) generated answer

"""

RELEVANCE_PROMPT = ""
CLAIM_EXTRACTION_PROMPT = ""
SUPPORT_PROMPT = ""
CORRECTNESS_PROMPT = ""