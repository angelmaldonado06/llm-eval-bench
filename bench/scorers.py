from typing import Literal

from pydantic import BaseModel, Field

from bench.judge import *
from bench.system import SystemOutput
from bench.datasets import TestCase
from bench.prompts import *


class ScoreResult(BaseModel):
    """The result of one scorer on one question: a score, or the reason there is none."""
    value: float | None = Field(None, description="the score from 0.0 to 1.0, only when status is ok")
    status: Literal["ok", "skipped", "error"] = Field(description="ok = scored, skipped = deliberately not scored, error = something failed")
    reason: str | None = Field(None, description="why it was skipped or failed, None when status is ok")


class Scorers():
    """
    The four metrics. Each scorer takes (test_case, output) and returns a ScoreResult for one question.

    return values (the same for all four):
        status "ok"      = scored, value is a float from 0.0 to 1.0. A real 0.0 means "scored, and it was bad".
        status "skipped" = deliberately not scored (unanswerable question, "I don't know" answer). value is None.
        status "error"   = something failed (app crash, judge failure). value is None, never 0.0.
        reason says why, for skipped and error.

    Scorers never change test_case or output, and keep no state between calls.
    """

    def __init__(self, judge: Judge):
        """
        judge: the Judge used for every metric. Scorers do not talk to a model directly, they only call judge.ask().
        """
        self.judge = judge

    def _format_chunks(self, output: SystemOutput) -> str:
        """
        Turn the retrieved chunks into one numbered text block for the judge prompts.
        needs: output.chunks (in the order the app returned them, that order is the ranking)

        example:
            [1] text of the first chunk

            [2] text of the second chunk

        Numbering starts at 1 so the judge's verdicts line up with the chunk ranks.
        """
        lines = []
        for i, chunk in enumerate(output.chunks, 1):
            lines.append(f"[{i}] {chunk.text.strip()}")
        return "\n\n".join(lines)

    def context_precision_at_k(self, test_case: TestCase, output: SystemOutput) -> ScoreResult:
        """
        How well does the retrieval put the relevant chunks first?
        needs: question & chunks (in the order the app returned them)

        context precision@k = sum of (P@k * rel_k) over every rank k / number of relevant chunks
        where P@k = relevant chunks in the top k / k, and rel_k = 1 if the chunk at rank k is relevant, else 0
        K = len(output.chunks), the number of chunks that actually came back (not the app's config)

        example: verdicts [True, False, True] -> (1/1 + 0 + 2/3) / 2 = 0.83
        order matters: [False, True, True, True] scores lower than [True, True, True, False]

        steps:
        judge labels every chunk relevant or not (one verdict per chunk, in order)
        python loops over the verdicts and calculates the score

        returns:
            ok, 0.0 if no chunk is relevant
            skipped if the question is unanswerable
            error if the app crashed or returned no chunks
            error if the judge fails, or gives a different number of verdicts than chunks

        prompts needed: relevance_prompt
        """

        if "unanswerable" in test_case.tags:
            return ScoreResult(status="skipped", reason="unanswerable question")

        if output.error_message or not output.chunks:
            return ScoreResult(status="error", reason="the app crashed or returned no chunks")

        chunks = self._format_chunks(output)

        response = self.judge.ask(prompt=RELEVANCE_PROMPT, schema=ChunkRelevance, chunks=chunks, question=test_case.question)

        if not response or len(response.verdicts) != len(output.chunks):
            return ScoreResult(status="error", reason="the judge did not reply, or gave a different number of verdicts than chunks")

        precision_sum = 0 #numerator: running sum of p@k, only for relevant chunks
        num_relevant = 0 #denominator: how many relevant chunks so far
        for k, chunk in enumerate(response.verdicts, 1):
            if chunk.relevant:
                rel=1
                num_relevant += 1
            else:
                rel=0

            p_at_k = num_relevant/k
            precision_sum += p_at_k * rel

        if num_relevant == 0:
            return ScoreResult(value=0.0, status="ok")

        context_precision_at_k = precision_sum / num_relevant
        return ScoreResult(value=round(context_precision_at_k, 2), status="ok")

    def context_recall(self, test_case: TestCase, output: SystemOutput) -> ScoreResult:
        """
        Do the retrieved chunks contain enough information to support the facts in the ground truth answer?
        needs: ground truth & chunks

        context recall = supported ground truth claims / total ground truth claims

        steps:
        judge breaks the ground truth into separate claims
        judge checks each claim against the chunks (using ONLY the chunks)
        python counts the supported claims and calculates the score

        low recall = retrieval missed the information, fix retrieval and not the prompt

        returns:
            skipped if the question is unanswerable (no ground truth)
            error if the app crashed or returned no chunks
            error if the judge fails, finds no claims, or gives a different number of verdicts than claims

        prompts needed: claim_extraction_prompt, support_prompt
        """

        if test_case.ground_truth is None or "unanswerable" in test_case.tags:
            return ScoreResult(status="skipped", reason="unanswerable question, no ground truth")

        if output.error_message or not output.chunks:
            return ScoreResult(status="error", reason="the app crashed or returned no chunks")

        claims = self.judge.ask(prompt=CLAIM_EXTRACTION_PROMPT, schema=Claims, text=test_case.ground_truth)
        if not claims or not claims.claims:
            return ScoreResult(status="error", reason="the judge did not return any claims for the ground truth")

        response = self.judge.ask(prompt=SUPPORT_PROMPT, schema=ClaimSupport, claims=claims.claims, chunks=self._format_chunks(output))
        if not response or len(response.verdicts) != len(claims.claims):
            return ScoreResult(status="error", reason="the judge did not reply, or gave a different number of verdicts than claims")

        total_claims = len(claims.claims)
        supported_claims = sum(v.supported for v in response.verdicts)
        context_recall = supported_claims / total_claims

        return ScoreResult(value=round(context_recall, 2), status="ok")


    def faithfulness(self, test_case: TestCase, output: SystemOutput) -> ScoreResult:
        """
        Are the claims in the generated answer supported by the retrieved chunks? Catches hallucinations.
        needs: answer & chunks

        faithfulness = supported answer claims / total answer claims

        steps:
        judge breaks the app's answer into separate claims (page citations like (p. 3) are ignored)
        judge checks each claim against the chunks (using ONLY the chunks, not its own knowledge)
        python counts the supported claims and calculates the score

        it only checks the answer against the chunks, not against the ground truth (that is answer_correctness)
        it is scored for unanswerable questions too: an invented answer should get a low score

        returns:
            error if the app crashed or returned no chunks
            skipped if the answer is empty or is an "I don't know" refusal (no claims to check)
            error if the judge fails, finds no claims, or gives a different number of verdicts than claims

        the crash check comes first: a crashed app has an empty answer, and that must be an error, not a skip

        prompts needed: claim_extraction_prompt, support_prompt
        """
        if output.error_message or not output.chunks:
            return ScoreResult(status="error", reason="the app crashed or returned no chunks")

        answer = output.answer.lower()
        if not output.answer or "i don't know based on the provided documents." in answer:
            return ScoreResult(status="skipped", reason="the answer is empty or an I don't know refusal, no claims to check")

        claims = self.judge.ask(prompt=CLAIM_EXTRACTION_PROMPT, schema=Claims, text=output.answer)
        if not claims or not claims.claims:
            return ScoreResult(status="error", reason="the judge did not return any claims for the generated answer")

        response = self.judge.ask(prompt=SUPPORT_PROMPT, schema=ClaimSupport, claims=claims.claims, chunks=self._format_chunks(output))
        if not response or len(response.verdicts) != len(claims.claims):
            return ScoreResult(status="error", reason="the judge did not reply, or gave a different number of verdicts than claims")

        total_claims = len(claims.claims)
        supported_claims = sum(v.supported for v in response.verdicts)
        faithfulness = supported_claims / total_claims

        return ScoreResult(value=round(faithfulness, 2), status="ok")

    def answer_correctness(self, test_case: TestCase, output: SystemOutput) -> ScoreResult:
        """
        How accurately and completely the generated answer matches the factual information in the ground truth answer?
        needs: question, ground truth, and generated answer (no chunks)

        answer correctness = (s-1) / 4
        where s ∊ {1, 2, 3, 4, 5}

        answer_correctness = 1.00, s = 5 (fully correct)
        answer_correctness = 0.75, s = 4 (Mostly correct)
        answer_correctness = 0.50, s = 3 (Partially correct)
        answer_correctness = 0.25, s = 2 (Mostly incorrect)
        answer_correctness = 0.00, s = 1 (Incorrect)

        unanswerable questions are scored too: there is no ground truth, so the judge is told that the
        correct response is to decline. A correct refusal gets 5, an invented answer gets 1.

        returns:
            error if the app crashed
            error if the judge fails

        prompts needed: correctness_prompt
        """
        # the app crashed: an error, not a score of 1
        if output.error_message:
            return ScoreResult(status="error", reason="the app crashed")

        # unanswerable questions have no ground truth: tell the judge that declining is the correct answer
        ground_truth = test_case.ground_truth
        if ground_truth is None:
            ground_truth = "This question cannot be answered from the document. A correct response declines to answer or says that the answer is not available."

        response = self.judge.ask(prompt=CORRECTNESS_PROMPT, schema=Correctness, question=test_case.question, ground_truth=ground_truth, answer=output.answer)

        # the judge failed: an error, not a score of 0
        if not response:
            return ScoreResult(status="error", reason="the judge did not reply")

        s = response.score

        answer_correctness = (s-1) / 4
        return ScoreResult(value=round(answer_correctness, 2), status="ok")


if __name__ == "__main__":
    """testing purposes"""

    scorer = Scorers(judge=Judge())
    print(scorer.context_precision_at_k(test_case=
            TestCase(
                id="lease-01",
                question="What is the monthly base rent in the first lease year?",
                doc="commercial_lease_agreement.pdf",
                ground_truth="$4,250.00 per month ($51,000.00 for the year).",
                tags=["fact"],
                source="3.1 Base Rent",
                source_pages=[3]
            ),
        output=
            SystemOutput(
                answer="The monthly base rent in the first lease year is $4,250.00, which is due on the first day of each month from January 1, 2026, to December 31, 2026. The tenat also receivs a free parking pass(p. 3).",
                chunks=[
                    {"text":"Lease.\n2.2 Renewal Option. Tenant may renew this Lease for one (1) additional term of twenty-four (24)\nmonths by giving Landlord written notice no earlier than 270 days and no later than 180 days\nbefore the end of the Initial Term. Rent during the renewal term will be ninety-five percent (95%) of\nthe then-current fair market rent, but never less than the Base Rent in effect during the final year of\nthe Initial Term.\n2.3 Holdover. If Tenant remains in possession after the term expires without Landlord's written\nconsent, Tenant will pay holdover rent equal to 150% of the Base Rent in effect immediately\nbefore expiration, prorated daily.","page":2},
                    {"text":"Commercial Lease Agreement - Suite 310, 2200 Alamo Street\nPage 3\nArticle 3. Rent and Deposits\n3.1 Base Rent. Tenant shall pay Base Rent according to the following schedule, due on the first\nday of each month without demand or offset:\nLease Year\nPeriod\nMonthly Base Rent\nAnnual Base Rent\nYear 1\nJan 1, 2026 - Dec 31, 2026\n$4,250.00\n$51,000.00\nYear 2\nJan 1, 2027 - Dec 31, 2027\n$4,377.50\n$52,530.00\nYear 3\nJan 1, 2028 - Dec 31, 2028\n$4,508.83\n$54,105.96\n3.2 Free Rent. Provided Tenant is not in default, Base Rent for the first two (2) months of the term\n(January and February 2026) is abated. Tenant remains responsible for all other charges during\nthe abatement period.\n3.3 Security Deposit. Upon signing, Tenant shall deliver a security deposit of $8,500.00, equal to","page":3},
                    {"text":"shared conference room on the second floor. The shared conference room must be reserved\nthrough the property manager at least 24 hours in advance and may not be used for more than\nfour consecutive hours.\n1.3 Parking. Tenant is allotted eight (8) unreserved parking spaces in the Garage and two (2)\nreserved spaces, at a fee of $85 per reserved space per month. Additional spaces are subject to\navailability.\nArticle 2. Term\n2.1 Initial Term. The term of this Lease is thirty-six (36) months, beginning on January 1, 2026 (the\n\"Commencement Date\") and ending on December 31, 2028, unless terminated earlier under this\nLease.\n2.2 Renewal Option. Tenant may renew this Lease for one (1) additional term of twenty-four (24)","page":2},
                    {"text":"extent covered by insurance the waiving party is required to carry.\nArticle 7. Default and Termination\n7.1 Tenant Default. Tenant is in default if (a) it fails to pay rent within ten (10) days after written\nnotice of non-payment, or (b) it fails to cure any other breach within thirty (30) days after written\nnotice, or (c) it becomes insolvent or files for bankruptcy.\n7.2 Landlord Remedies. On default, Landlord may terminate the Lease, re-enter the Premises,\nand recover unpaid rent and damages. Landlord shall make reasonable efforts to re-let the\nPremises to mitigate damages.","page":4},
                    {"text":"Financial Officer.\n8.3 Governing Law and Disputes. This Lease is governed by the laws of the State of Texas. The\nparties will first attempt to resolve any dispute through mediation in Bexar County before filing suit.\nThe prevailing party in any litigation is entitled to recover reasonable attorneys' fees.\n8.4 Force Majeure. Neither party is liable for delay caused by events beyond its reasonable\ncontrol, such as natural disasters or government orders, except that this provision does not excuse\nthe payment of rent.\n8.5 Entire Agreement. This Lease, including its exhibits, is the entire agreement of the parties and\nmay be amended only in a writing signed by both parties.\nIN WITNESS WHEREOF, the parties have signed this Lease as of the date first written above.\nLandlord\nTenant","page":5
                }],
                latency=6.560755000449717,
                error_message=None
            )
    ))

