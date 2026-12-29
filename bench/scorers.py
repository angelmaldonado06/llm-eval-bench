from bench.judge import *
from bench.system import SystemOutput
from bench.datasets import TestCase
from bench.prompts import *

class Scorers():
    def __init__(self, judge: Judge):
        self.judge = judge

    def _format_chunks(self, output: SystemOutput) -> str:
        """One numbered text block: [1] text, [2] text, ..."""
        lines = []
        for i, chunk in enumerate(output.chunks, 1):
            lines.append(f"[{i}] {chunk.text.strip()}")
        return "\n\n".join(lines)

    def context_precision_at_k(self, test_case: TestCase, output: SystemOutput) -> float | None:
        """ How well the retreival system ranks relevant chunks? """

        if "unanswerable" in test_case.tags:
            return None
        
        if output.error_message or not output.chunks:
            return None

        chunks = self._format_chunks(output)

        response = self.judge.ask(prompt=RELEVANCE_PROMPT, schema=ChunkRelevance, chunks=chunks, question=test_case.question)

        if not response or len(response.verdicts) != len(output.chunks):
            print("Judge didnt reply or the verdicts are not equal to the number of chunks.")
            return None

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
            return 0.0
        
        score = precision_sum / num_relevant
        return round(score, 2)
    
    def context_recall(self, test_case: TestCase, output: SystemOutput) -> float | None:
        """Do the retreived chunks contain enough information to support the facts in the ground truth answer?"""

        if test_case.ground_truth is None or "unanswerable" in test_case.tags:
            return None
        
        if output.error_message or not output.chunks:
            return None

        claims = self.judge.ask(prompt=CLAIM_EXTRACTION_PROMPT, schema=Claims, text=test_case.ground_truth)
        if not claims or not claims.claims:
            print("Judge didnt return any claims for the ground truth.")
            return None

        response = self.judge.ask(prompt=SUPPORT_PROMPT, schema=ClaimSupport, claims=claims.claims, chunks=self._format_chunks(output))
        if not response or len(response.verdicts) != len(claims.claims):
            print("Judge didnt reply or the verdicts are not equal to the number of claims.")
            return None

        total_claims = len(claims.claims)
        supported_claims = sum(v.supported for v in response.verdicts)
        score = supported_claims / total_claims

        return round(score, 2)
    

    def faithfulness(self, test_case: TestCase, output: SystemOutput) -> float | None:
        """ does the generated answer contains factual claims supported by the retreived information? """
        output.answer = output.answer.lower()
        if not output.answer or "i don't know based on the provided documents." in output.answer:
            print("Judge didn't know based on the provided docs or there was no output answer")
            return None

        if output.error_message or not output.chunks:
            print("output error message or there was no output chunks")
            return None

        claims = self.judge.ask(prompt=CLAIM_EXTRACTION_PROMPT, schema=Claims, text=output.answer)
        if not claims or not claims.claims: 
            print("Judge didnt return any claims for the generated answer.")
            return None
        
        response = self.judge.ask(prompt=SUPPORT_PROMPT, schema=ClaimSupport, claims=claims.claims, chunks=self._format_chunks(output))
        if not response or len(response.verdicts) != len(claims.claims):
            print("Judge didnt reply or the verdicts are not equal to the number of claims.")
            return None

        total_claims = len(claims.claims)
        supported_claims = sum(v.supported for v in response.verdicts)
        score = supported_claims / total_claims

        return round(score, 2)

    def answer_correctness(self, test_case: TestCase, output: SystemOutput) -> float | None:
        """
        needs: question, ground truth, and chunks
        """
        return 0






if __name__ == "__main__":
    scorer = Scorers(judge=Judge())
    print(scorer.faithfulness(
        test_case=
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

