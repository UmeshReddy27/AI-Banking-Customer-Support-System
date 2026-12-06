
from src.pipeline import customer_support_pipeline

test_queries = [
    "Someone transferred ₹75,000 from my account without permission.",
    "I think someone has stolen my banking credentials.",
    "My account is frozen because of KYC.",
    "I need help understanding my loan eligibility.",
    "I forgot my ATM PIN and can't reset it online."
]

for i, query in enumerate(test_queries, 1):

    print("\n" + "=" * 70)
    print(f"TEST CASE {i}")
    print("=" * 70)

    result = customer_support_pipeline(query)

    print("\nQUERY:")
    print(result["query"])

    print("\nCATEGORY:")
    print(result["category"])

    print("\nRISK:")
    print(result["risk_assessment"])

    print("\nGENERATED RESPONSE:")
    print(result["response"])

    print("\nSUGGESTED ACTIONS:")

    for action in result["suggested_actions"]:
        print("-", action)
