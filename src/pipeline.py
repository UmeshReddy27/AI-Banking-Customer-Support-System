
import re
import pickle
import joblib
import faiss
import ollama
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache
from sentence_transformers import SentenceTransformer


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "support_tickets_clean.csv"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "notebooks"
    / "saved_model"
)

EMBEDDING_PATH = MODEL_DIR / "minilm_embedding_model"
SVM_PATH = MODEL_DIR / "minilm_svm.pkl"
LABEL_PATH = MODEL_DIR / "label_mapping.pkl"

VECTOR_STORE_DIR = (
    PROJECT_ROOT
    / "notebooks"
    / "vector_store"
)

POLICY_INDEX_PATH = VECTOR_STORE_DIR / "policy_faiss.index"
POLICY_METADATA_PATH = VECTOR_STORE_DIR / "policy_metadata.pkl"

POLICY_DIR = PROJECT_ROOT / "data" / "policies"


# ==========================================================
# 2. LOAD ALL PROJECT RESOURCES
# ==========================================================

@lru_cache(maxsize=1)
def load_resources():

    print("Loading Banking Customer Support Pipeline...")

    # ------------------------------------------------------
    # Load cleaned ticket dataset
    # ------------------------------------------------------

    tickets = pd.read_csv(DATA_PATH)

    tickets["category"] = tickets["category"].str.strip()
    tickets["sub_category"] = tickets["sub_category"].str.strip()

    # ------------------------------------------------------
    # Load MiniLM embedding model
    # ------------------------------------------------------

    embedding_model = SentenceTransformer(
        str(EMBEDDING_PATH),
        device="cpu"
    )

    # ------------------------------------------------------
    # Load trained SVM classifier
    # ------------------------------------------------------

    svm_model = joblib.load(SVM_PATH)

    # ------------------------------------------------------
    # Load label mapping
    # ------------------------------------------------------

    with open(LABEL_PATH, "rb") as f:
        label_mapping = pickle.load(f)

    id_to_label = {
        value: key
        for key, value in label_mapping.items()
    }

    # ------------------------------------------------------
    # Load policy FAISS index
    # ------------------------------------------------------

    policy_index = faiss.read_index(
        str(POLICY_INDEX_PATH)
    )

    # ------------------------------------------------------
    # Load matching policy metadata
    # ------------------------------------------------------

    with open(POLICY_METADATA_PATH, "rb") as f:
        policy_chunks = pickle.load(f)

    if policy_index.ntotal != len(policy_chunks):
        raise ValueError(
            "Policy FAISS index and metadata record counts do not match."
        )

    if policy_index.d != embedding_model.get_sentence_embedding_dimension():
        raise ValueError(
            "Policy FAISS index dimension does not match the embedding model."
        )

    # ------------------------------------------------------
    # Create normalized resolution templates
    # ------------------------------------------------------

    knowledge_df = tickets[
        [
            "category",
            "sub_category",
            "query_text",
            "resolution_text"
        ]
    ].copy()

    def normalize_resolution(text):

        text = str(text).lower()

        # Normalize ticket references
        text = re.sub(
            r'#?tkt\d+',
            '<ticket_id>',
            text
        )

        # Normalize Indian currency amounts
        text = re.sub(
            r'₹\s*[\d,]+',
            '<amount>',
            text
        )

        # Normalize CIBIL scores
        text = re.sub(
            r'cibil score \(\d+\)',
            'cibil score <score>',
            text
        )

        # Normalize whitespace
        text = re.sub(
            r'\s+',
            ' ',
            text
        ).strip()

        return text

    knowledge_df["resolution_template"] = (
        knowledge_df["resolution_text"]
        .apply(normalize_resolution)
    )

    # ------------------------------------------------------
    # Create knowledge documents
    # ------------------------------------------------------

    knowledge_docs = (
        knowledge_df
        .groupby(
            [
                "category",
                "sub_category",
                "resolution_template"
            ],
            dropna=False
        )
        .agg(
            query_examples=(
                "query_text",
                lambda x: list(dict.fromkeys(x))
            ),
            occurrences=("query_text", "count")
        )
        .reset_index()
    )

    knowledge_docs.insert(
        0,
        "document_id",
        [
            f"DOC_{i:03d}"
            for i in range(
                1,
                len(knowledge_docs) + 1
            )
        ]
    )

    knowledge_docs["category"] = (
        knowledge_docs["category"].str.strip()
    )

    knowledge_docs["sub_category"] = (
        knowledge_docs["sub_category"].str.strip()
    )

    # ------------------------------------------------------
    # Prepare document text
    # ------------------------------------------------------

    knowledge_docs["document_text"] = (
        knowledge_docs.apply(
            lambda row: (
                f"Category: {row['category']}. "
                f"Customer issue: {row['sub_category']}. "
                f"Example queries: "
                f"{'; '.join(row['query_examples'])}. "
                f"Resolution: {row['resolution_template']}"
            ),
            axis=1
        )
    )

    # ------------------------------------------------------
    # Generate resolution document embeddings
    # ------------------------------------------------------

    documents = knowledge_docs[
        "document_text"
    ].tolist()

    document_embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    document_embeddings = np.asarray(
        document_embeddings,
        dtype=np.float32
    )

    # ------------------------------------------------------
    # Create category-specific FAISS indexes
    # ------------------------------------------------------

    category_indexes = {}

    for category in knowledge_docs["category"].unique():

        positions = np.where(
            knowledge_docs["category"].values == category
        )[0]

        category_embeddings = document_embeddings[
            positions
        ].astype("float32")

        category_index = faiss.IndexFlatIP(
            category_embeddings.shape[1]
        )

        category_index.add(category_embeddings)

        category_indexes[category] = {
            "index": category_index,
            "positions": positions
        }

    # ------------------------------------------------------
    # Create non-fraud risk mapping
    # ------------------------------------------------------

    non_fraud_tickets = tickets[
        tickets["category"] != "Fraud/Unauthorized"
    ]

    risk_mapping = (
        non_fraud_tickets
        .groupby(
            ["category", "sub_category"]
        )["risk_level"]
        .agg(lambda x: x.mode()[0])
        .to_dict()
    )

    risk_mapping = {
        (
            category.strip(),
            sub_category.strip()
        ): risk

        for (category, sub_category), risk
        in risk_mapping.items()
    }

    # ------------------------------------------------------
    # Verify policy directory
    # ------------------------------------------------------

    if not POLICY_DIR.exists():
        raise FileNotFoundError(
            f"Policy directory not found: {POLICY_DIR}"
        )

    policy_files = list(
        POLICY_DIR.glob("*.txt")
    )

    if not policy_files:
        raise FileNotFoundError(
            "No policy text files found."
        )

    resources = {

        "tickets": tickets,

        "embedding_model": embedding_model,

        "svm_model": svm_model,

        "label_mapping": label_mapping,

        "id_to_label": id_to_label,

        "knowledge_docs": knowledge_docs,

        "document_embeddings": document_embeddings,

        "category_indexes": category_indexes,

        "policy_index": policy_index,

        "policy_chunks": policy_chunks,

        "risk_mapping": risk_mapping

    }

    print("Pipeline resources loaded successfully!")

    print("Knowledge documents:", len(knowledge_docs))
    print("Resolution categories:", list(category_indexes.keys()))
    print("Policy vectors:", policy_index.ntotal)
    print("Policy files:", len(policy_files))

    return resources


# ==========================================================
# 3. INTENT CLASSIFICATION
# ==========================================================

def predict_intent(query):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    resources = load_resources()

    embedding = resources["embedding_model"].encode(
        [query],
        normalize_embeddings=True
    )

    prediction = resources["svm_model"].predict(
        embedding
    )[0]

    return resources["id_to_label"][prediction]


# ==========================================================
# 4. NON-FRAUD RISK ASSESSMENT
# ==========================================================

def assess_non_fraud_risk(category, sub_category):

    resources = load_resources()

    key = (category, sub_category)

    risk_level = resources["risk_mapping"].get(key)

    if risk_level is None:

        return {
            "risk_level": "Needs Human Review",
            "reason": "No matching subcategory in risk mapping."
        }

    return {
        "risk_level": risk_level,
        "reason": "Based on historical dataset subcategory mapping."
    }


# ==========================================================
# 5. FRAUD RISK ASSESSMENT
# ==========================================================

def assess_fraud_risk(query):

    query_lower = query.lower()

    # Extract transaction amounts
    amounts = re.findall(
        r'₹\s*([\d,]+)',
        query
    )

    amount = None

    if amounts:

        amount = max(
            int(a.replace(",", ""))
            for a in amounts
        )

    # High-risk indicators
    high_indicators = [
        "sim swap",
        "phishing",
        "cross-border",
        "account takeover",
        "took over my account",
        "account was taken over",
        "stolen credentials",
        "stolen my banking credentials",
        "someone stole my banking credentials",
        "banking credentials stolen",
        "credentials were stolen",
        "my credentials were stolen",
        "stolen my password",
        "someone stole my password",
        "password compromised",
        "login credentials compromised",
        "someone has my banking password",
        "someone accessed my account without permission",
        "unauthorized access to my account"
    ]

    if any(
        term in query_lower
        for term in high_indicators
    ):

        return {
            "risk_level": "High",
            "reason": (
                "Potential credential compromise or account takeover "
                "identified under the project's fraud risk rules."
            )
        }

    # Duplicate charge detection
    duplicate_indicators = [
        "duplicate charge",
        "duplicate payment",
        "charged twice",
        "charged two times",
        "charged again",
        "same transaction charged again",
        "charged for the same purchase twice",
        "same purchase",
        "double charged"
    ]

    if any(
        term in query_lower
        for term in duplicate_indicators
    ):

        return {
            "risk_level": "Low",
            "reason": (
                "Suspected duplicate charge, classified as Low Risk "
                "under the supplied project policy."
            )
        }

    # Subscription disputes
    if "subscription" in query_lower:

        return {
            "risk_level": "Low",
            "reason": "Subscription dispute."
        }

    # Amount-based assessment
    if amount is not None and amount > 50000:

        return {
            "risk_level": "High",
            "reason": "Transaction amount exceeds ₹50,000."
        }

    if amount is not None and amount >= 10000:

        return {
            "risk_level": "Medium",
            "reason": (
                "Transaction amount falls between ₹10,000 and ₹50,000."
            )
        }

    if amount is not None and amount < 10000:

        return {
            "risk_level": "Low",
            "reason": "Transaction amount is below ₹10,000."
        }

    return {
        "risk_level": "Needs Human Review",
        "reason": (
            "Insufficient information to determine risk "
            "under the supplied policy."
        )
    }


# ==========================================================
# 6. UNIFIED RISK ASSESSMENT
# ==========================================================

def assess_risk(query, category, sub_category):

    if category == "Fraud/Unauthorized":

        result = assess_fraud_risk(query)

    else:

        result = assess_non_fraud_risk(
            category,
            sub_category
        )

    return {
        "category": category,
        "sub_category": sub_category,
        "risk_level": result["risk_level"],
        "reason": result["reason"]
    }


# ==========================================================
# 7. COMBINED CUSTOMER SUPPORT RETRIEVAL
# ==========================================================

def combined_customer_support_retrieval(
    query,
    top_k=3,
    resolution_threshold=0.35,
    policy_threshold=0.25,
    risk_threshold=0.60
):

    resources = load_resources()

    # STEP 1: Predict intent
    predicted_category = predict_intent(query)

    # STEP 2: Generate query embedding
    query_embedding = resources[
        "embedding_model"
    ].encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype("float32")

    # STEP 3: Initialize results
    resolution_results = []

    risk_result = {
        "category": predicted_category,
        "sub_category": None,
        "risk_level": "Needs Human Review",
        "reason": "Unable to retrieve a matching subcategory.",
        "matched_sub_category": None,
        "retrieval_similarity": 0.0
    }

    category_data = resources[
        "category_indexes"
    ].get(predicted_category)

    # STEP 4: Retrieve category-specific resolutions
    if category_data is not None:

        scores, indices = category_data["index"].search(
            query_embedding,
            min(
                top_k,
                category_data["index"].ntotal
            )
        )

        for score, local_idx in zip(
            scores[0],
            indices[0]
        ):

            if (
                local_idx == -1
                or score < resolution_threshold
            ):
                continue

            original_idx = category_data[
                "positions"
            ][local_idx]

            doc = resources[
                "knowledge_docs"
            ].iloc[int(original_idx)]

            resolution_results.append({
                "document_id": doc["document_id"],
                "category": doc["category"],
                "similarity": float(score),
                "resolution": doc["resolution_template"]
            })

        # STEP 5: Find closest subcategory
        risk_scores, risk_indices = category_data[
            "index"
        ].search(
            query_embedding,
            1
        )

        risk_similarity = float(
            risk_scores[0][0]
        )

        risk_local_idx = int(
            risk_indices[0][0]
        )

        sub_category = None

        if risk_local_idx != -1:

            original_idx = category_data[
                "positions"
            ][risk_local_idx]

            matched_doc = resources[
                "knowledge_docs"
            ].iloc[int(original_idx)]

            sub_category = matched_doc["sub_category"]

        # STEP 6: Risk assessment

        # Fraud uses the supplied query-based rules directly.
        if predicted_category == "Fraud/Unauthorized":

            risk_result = assess_risk(
                query,
                predicted_category,
                sub_category
            )

            risk_result["matched_sub_category"] = sub_category

            risk_result["retrieval_similarity"] = risk_similarity

        # Non-fraud uses historical mapping only above threshold.
        elif (
            risk_similarity >= risk_threshold
            and sub_category is not None
        ):

            risk_result = assess_risk(
                query,
                predicted_category,
                sub_category
            )

            risk_result["matched_sub_category"] = sub_category

            risk_result["retrieval_similarity"] = risk_similarity

        else:

            risk_result = {
                "category": predicted_category,
                "sub_category": None,
                "risk_level": "Needs Human Review",
                "reason": "Low subcategory retrieval confidence.",
                "matched_sub_category": None,
                "retrieval_similarity": risk_similarity
            }

    # STEP 7: Retrieve relevant policies
    policy_results = []

    policy_index = resources["policy_index"]
    policy_chunks = resources["policy_chunks"]

    scores, indices = policy_index.search(
        query_embedding,
        policy_index.ntotal
    )

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1 or score < policy_threshold:
            continue

        chunk = policy_chunks[idx]

        if chunk.get("category") != predicted_category:
            continue

        policy_results.append({
            "source": chunk.get("source", "Unknown"),
            "category": chunk.get("category"),
            "similarity": float(score),
            "policy": chunk["text"]
        })

        if len(policy_results) >= top_k:
            break

    # STEP 8: Return combined results
    return {
        "query": query,
        "predicted_category": predicted_category,
        "risk_assessment": risk_result,
        "resolutions": resolution_results,
        "policies": policy_results
    }


# ==========================================================
# 8. POLICY AVAILABILITY
# ==========================================================

def check_policy_availability(retrieval_result):

    category = retrieval_result["predicted_category"]
    policies = retrieval_result["policies"]

    if not policies:

        return {
            "available": False,
            "category": category,
            "message": "No relevant policy documents retrieved."
        }

    return {
        "available": True,
        "category": category,
        "message": (
            f"{len(policies)} relevant policy chunks retrieved."
        )
    }


# ==========================================================
# 9. KYC FREEZE GUIDANCE
# ==========================================================

def extract_kyc_freeze_guidance(retrieval_result):

    if retrieval_result["predicted_category"] != "KYC":
        return []

    query = retrieval_result["query"].lower()

    if "frozen" not in query and "freeze" not in query:
        return []

    guidance = []

    for item in retrieval_result["policies"]:

        policy = item["policy"]

        if "Right to update KYC information at any branch" in policy:

            guidance.append(
                "You can request a KYC information update "
                "at a bank branch."
            )

        if "Right to appeal account freeze decision" in policy:

            guidance.append(
                "You can ask the bank about the process "
                "for appealing an account-freeze decision."
            )

    return guidance


# ==========================================================
# 10. LOAN ELIGIBILITY GUIDANCE
# ==========================================================

def extract_loan_eligibility_guidance(retrieval_result):

    if retrieval_result["predicted_category"] != "Loan":
        return []

    query = retrieval_result["query"].lower()

    eligibility_keywords = [
        "eligibility",
        "eligible",
        "qualify",
        "qualification",
        "requirements",
        "criteria"
    ]

    if not any(
        word in query
        for word in eligibility_keywords
    ):
        return []

    guidance = []

    for item in retrieval_result["policies"]:

        policy_text = item["policy"]

        if "ELIGIBILITY CRITERIA" in policy_text.upper():

            guidance.append({
                "source": item["source"],
                "similarity": item["similarity"],
                "guidance": policy_text
            })

    return guidance


# ==========================================================
# 11. GENERATE EMPATHETIC OPENING USING OLLAMA
# ==========================================================

def generate_empathetic_opening(query):

    try:

        response = ollama.chat(
            model="llama3.2:1b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a professional banking customer support assistant. "
                        "Write exactly one short, empathetic sentence acknowledging "
                        "the customer's problem. "
                        "Do not provide solutions, procedures, promises, "
                        "contact details, or guarantees."
                    )
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            options={
                "temperature": 0.1,
                "num_predict": 60
            }
        )

        return response["message"]["content"].strip()

    except Exception:

        return (
            "Thank you for contacting us. "
            "I understand your concern and will help guide you."
        )


# ==========================================================
# 12. CUSTOMER RESPONSE GENERATION
# ==========================================================

def generate_customer_response(query, retrieval_result):

    response_parts = []

    category = retrieval_result["predicted_category"]

    risk_info = retrieval_result["risk_assessment"]

    risk_level = risk_info["risk_level"]
    risk_reason = risk_info["reason"]

    query_lower = query.lower()

    # STEP 1: Empathetic opening
    opening = generate_empathetic_opening(query)

    response_parts.append(opening)

    # STEP 2: Check policy availability
    policy_status = check_policy_availability(
        retrieval_result
    )

    if not policy_status["available"]:

        response_parts.append(
            "I could not find specific policy guidance for this issue "
            "in the available knowledge base. Please contact the bank "
            "through its verified official support channels for assistance."
        )

    else:

        # STEP 3: Fraud response
        if category == "Fraud/Unauthorized":

            if risk_level == "High":

                if (
                    "credential compromise" in risk_reason.lower()
                    or "account takeover" in risk_reason.lower()
                ):

                    response_parts.append(
                        "Your concern has been flagged as High Risk because "
                        "it may involve compromised banking credentials or "
                        "potential unauthorized account access. This requires "
                        "immediate review by the bank's fraud support team."
                    )

                else:

                    response_parts.append(
                        "Your concern has been classified as High Risk under "
                        "the supplied fraud-handling policy. "
                        f"Reason: {risk_reason}"
                    )

                response_parts.append(
                    "Please contact the bank immediately through its verified "
                    "official support channels. Ask the fraud support team "
                    "to review the situation and advise on securing your "
                    "account and payment instruments."
                )

            elif risk_level == "Medium":

                response_parts.append(
                    "Your concern has been classified as Medium Risk under "
                    "the supplied fraud-handling policy. "
                    f"Reason: {risk_reason}"
                )

                response_parts.append(
                    "Please contact the bank's verified support channels "
                    "and request a review of the disputed transaction."
                )

            elif risk_level == "Low":

                response_parts.append(
                    "Your concern has been classified as Low Risk under "
                    "the supplied fraud-handling policy. "
                    f"Reason: {risk_reason}"
                )

                response_parts.append(
                    "Please contact the bank through its verified support "
                    "channels to request a review and guidance on the "
                    "appropriate resolution process."
                )

            else:

                response_parts.append(
                    "There is insufficient information to determine the "
                    "fraud risk level. The issue requires human review."
                )

                response_parts.append(
                    "Please contact the bank through its verified official "
                    "support channels and provide the relevant details."
                )

        # STEP 4: Non-fraud risk response
        else:

            if risk_level == "High":

                response_parts.append(
                    "Your issue has been classified as High Risk based on "
                    "the historical support records in the project dataset. "
                    "It should be reviewed by the relevant bank support team."
                )

            elif risk_level == "Medium":

                response_parts.append(
                    "Your issue has been classified as Medium Risk based on "
                    "the historical support records in the project dataset. "
                    "The support team should review your concern."
                )

            elif risk_level == "Low":

                response_parts.append(
                    "Your issue has been classified as Low Risk based on "
                    "the historical support records in the project dataset. "
                    "It can be handled through the standard support process."
                )

            else:

                response_parts.append(
                    "There is insufficient information to determine the "
                    "risk level confidently. Your issue should be reviewed "
                    "by a human support representative."
                )

            # STEP 5: KYC guidance
            kyc_guidance = extract_kyc_freeze_guidance(
                retrieval_result
            )

            if kyc_guidance:

                response_parts.append(
                    "Based on the available KYC policy document:"
                )

                for guidance in kyc_guidance:
                    response_parts.append(
                        f"- {guidance}"
                    )

            # STEP 6: Loan eligibility guidance
            loan_guidance = extract_loan_eligibility_guidance(
                retrieval_result
            )

            if loan_guidance:

                response_parts.append(
                    "I found relevant loan eligibility information "
                    "in the available loan policy document:"
                )

                for item in loan_guidance:
                    response_parts.append(
                        item["guidance"]
                    )

                response_parts.append(
                    "These are the eligibility criteria listed in the "
                    "provided project policy. Actual eligibility depends "
                    "on the bank's assessment and verification."
                )

            # STEP 7: Loan restructuring guidance
            if category == "Loan":

                restructuring_keywords = [
                    "restructure",
                    "restructuring",
                    "lost my job",
                    "job loss",
                    "cannot afford",
                    "can't afford",
                    "unable to pay",
                    "emi difficulty",
                    "emi payment",
                    "missed emi",
                    "repayment difficulty",
                    "repayment problem",
                    "loan repayment"
                ]

                is_restructuring_query = any(
                    keyword in query_lower
                    for keyword in restructuring_keywords
                )

                if is_restructuring_query:

                    response_parts.append(
                        "I could not find specific loan restructuring or "
                        "EMI relief instructions for your situation in the "
                        "available policy documents. Please contact the "
                        "bank's loan support team to discuss the options "
                        "available for your circumstances. A human "
                        "representative should review your case."
                    )

            # STEP 8: General support direction
            response_parts.append(
                "For further assistance, please contact the relevant bank "
                "support team through its verified official channels."
            )

    # STEP 9: Fraud security reminder
    if category == "Fraud/Unauthorized":

        response_parts.append(
            "Never share your PIN, OTP, CVV, password or full card details "
            "with anyone."
        )

    # STEP 10: Safety disclaimer
    response_parts.append(
        "This response does not confirm that any account, card, refund "
        "or banking action has been completed."
    )

    return "\n\n".join(response_parts)


# ==========================================================
# 13. ACTION RECOMMENDATION LAYER
# ==========================================================

def suggest_next_actions(retrieval_result):

    category = retrieval_result["predicted_category"]

    risk_info = retrieval_result["risk_assessment"]

    risk_level = risk_info["risk_level"]

    actions = []

    # FRAUD / UNAUTHORIZED
    if category == "Fraud/Unauthorized":

        if risk_level == "High":

            actions = [
                "Escalate the case to the fraud support team immediately.",
                "Request an urgent review of the reported transaction or account activity.",
                "Ask the bank to advise on securing the account and payment instruments."
            ]

        elif risk_level == "Medium":

            actions = [
                "Forward the case to the fraud support team for review.",
                "Request verification of the disputed transaction.",
                "Review the case for possible unauthorized activity."
            ]

        elif risk_level == "Low":

            actions = [
                "Route the case to the standard customer support team.",
                "Request a review of the reported charge or transaction."
            ]

        else:

            actions = [
                "Escalate the case for human review.",
                "Request additional information about the suspicious activity.",
                "Do not make a final risk decision without further investigation."
            ]

    # KYC
    elif category == "KYC":

        actions = [
            "Forward the query to the KYC support team.",
            "Review the customer's KYC verification status.",
            "Request relevant KYC documents through verified bank channels if required."
        ]

        if risk_level == "Needs Human Review":

            actions.append(
                "Escalate the case for manual review."
            )

    # ACCOUNT ACCESS
    elif category == "Account Access":

        actions = [
            "Forward the issue to the account support team.",
            "Review the customer's reported account access problem."
        ]

        if risk_level == "Needs Human Review":

            actions.append(
                "Request human verification before recommending an account action."
            )

    # LOAN
    elif category == "Loan":

        actions = [
            "Forward the query to the loan support team.",
            "Review the customer's loan-related concern.",
            "Verify the relevant loan information before providing further guidance."
        ]

        if risk_level == "Needs Human Review":

            actions.append(
                "Escalate the case to a human representative for review."
            )

    # FALLBACK
    else:

        actions = [
            "Route the query to the appropriate customer support team.",
            "Request human review to identify the customer's concern."
        ]

    return {
        "category": category,
        "risk_level": risk_level,
        "suggested_actions": actions
    }


# ==========================================================
# 14. COMPLETE CUSTOMER SUPPORT PIPELINE
# ==========================================================

def customer_support_pipeline(query):

    # INPUT VALIDATION
    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Please enter a valid customer query."
        )

    query = query.strip()

    # STEP 1: Retrieval
    retrieval_result = combined_customer_support_retrieval(
        query
    )

    # STEP 2: Response generation
    response = generate_customer_response(
        query,
        retrieval_result
    )

    # STEP 3: Action recommendation
    action_result = suggest_next_actions(
        retrieval_result
    )

    # STEP 4: Final output
    return {

        "query": query,

        "category": retrieval_result[
            "predicted_category"
        ],

        "risk_assessment": retrieval_result[
            "risk_assessment"
        ],

        "retrieval_result": retrieval_result,

        "response": response,

        "suggested_actions": action_result[
            "suggested_actions"
        ]

    }


# ==========================================================
# 15. INITIALIZE PIPELINE
# ==========================================================

def initialize_pipeline():

    load_resources()

    return True
