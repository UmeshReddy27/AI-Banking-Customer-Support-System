
import re
import streamlit as st

from src.pipeline import (
    initialize_pipeline,
    customer_support_pipeline
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Banking AI Assistant",
    page_icon="🏦",
    layout="wide"
)

st.markdown("""
<style>

/* Main page width */
.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Chat message containers */
div[data-testid="stChatMessage"] {
    padding: 1.2rem;
    border-radius: 14px;
    margin-bottom: 1rem;
    border: 1px solid rgba(128, 128, 128, 0.2);
}

/* Customer message */
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-user"]
) {
    background-color: rgba(100, 140, 220, 0.08);
}

/* Assistant message */
div[data-testid="stChatMessage"]:has(
    [data-testid="chatAvatarIcon-assistant"]
) {
    background-color: rgba(100, 180, 140, 0.08);
}

/* Message text spacing */
div[data-testid="stChatMessage"] p {
    line-height: 1.7;
}

/* Suggested action spacing */
div[data-testid="stChatMessage"] ol {
    line-height: 2;
}

/* Analysis section spacing */
.analysis-section {
    margin-top: 2rem;
}

</style>
""", unsafe_allow_html=True)



# =====================================================
# SESSION STATE
# =====================================================

if "chat_result" not in st.session_state:
    st.session_state.chat_result = None

if "chat_query" not in st.session_state:
    st.session_state.chat_query = None


# =====================================================
# LOAD PIPELINE
# =====================================================

@st.cache_resource
def load_pipeline():
    initialize_pipeline()
    return True


# =====================================================
# FORMAT AI RESPONSE
# =====================================================

def format_response(response):
    """
    Improve formatting of numbered policy sections
    without changing their actual content.
    """

    if not response:
        return ""

    # Add line breaks before numbered subsections.
    response = re.sub(
        r'\s+(?=(?:\d+\.\d+)\s)',
        '\n\n',
        response
    )

    # Separate numbered main headings.
    response = re.sub(
        r'\s+(?=\d+\.\s+[A-Z])',
        '\n\n',
        response
    )

    # Improve bullet formatting.
    response = re.sub(
        r'\s+-\s+',
        '\n- ',
        response
    )

    return response.strip()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🏦 Banking AI")

    st.divider()

    st.subheader("System Information")

    st.write("**Intent Classification:** Active")
    st.write("**RAG Retrieval:** FAISS")
    st.write("**Embedding Model:** MiniLM")
    st.write("**Language Model:** Llama 3.2")
    st.write("**Risk Assessment:** Rule-based")

    st.divider()

    st.info(
        "This application provides AI-generated "
        "suggestions for human banking support representatives."
    )


# =====================================================
# MAIN HEADER
# =====================================================

st.title("🏦 AI-Powered Banking Support System")

st.subheader(
    "Intelligent Customer Support & Fraud Intelligence"
)

st.caption(
    "NLP • Retrieval Augmented Generation • FAISS • LLM"
)

st.divider()


# =====================================================
# INITIALIZE PIPELINE
# =====================================================

try:

    with st.spinner("Loading AI support system..."):
        load_pipeline()

except Exception as e:

    st.error("Unable to initialize the AI pipeline.")
    st.exception(e)
    st.stop()


# =====================================================
# RESET CHAT
# =====================================================

def reset_chat():

    st.session_state.chat_result = None
    st.session_state.chat_query = None


# =====================================================
# CHAT INTERFACE
# =====================================================

st.header("💬 Customer Support Chat")

st.caption(
    "Enter a banking query. The AI will analyze it "
    "and provide one response with suggested actions."
)


if st.session_state.chat_result is None:

    query = st.chat_input(
        "Describe your banking issue..."
    )

    if query:

        if not query.strip():

            st.warning("Please enter a valid query.")

        else:

            try:

                with st.spinner(
                    "Banking AI is analyzing your query..."
                ):

                    result = customer_support_pipeline(query)

                st.session_state.chat_query = query
                st.session_state.chat_result = result

                st.rerun()

            except Exception as e:

                st.error("Unable to process your query.")
                st.exception(e)


# =====================================================
# DISPLAY CHAT - CUSTOMER FIRST, AI SECOND
# =====================================================

if st.session_state.chat_result is not None:

    result = st.session_state.chat_result

    # Customer message
    with st.chat_message("user"):

        st.markdown(
            st.session_state.chat_query
        )

    # AI response and suggested actions
    with st.chat_message("assistant", avatar="🏦"):

        st.markdown("**Banking AI**")

        st.markdown(
            format_response(result["response"])
        )

        st.divider()

        st.markdown("**Suggested Actions**")

        actions = result.get("suggested_actions", [])

        if actions:

            for i, action in enumerate(actions, 1):

                st.markdown(f"{i}. {action}")

        else:

            st.write("No suggested actions available.")

        st.caption(
            "AI-generated guidance. Banking actions require "
            "verification and human authorization."
        )

    # Reset button
    st.divider()

    left, center, right = st.columns([1, 2, 1])

    with center:

        st.button(
            "🔄 Reset Chat",
            use_container_width=True,
            on_click=reset_chat
        )


# =====================================================
# ANALYSIS RESULTS - OUTSIDE CHAT
# =====================================================

if st.session_state.chat_result is not None:

    result = st.session_state.chat_result

    risk_info = result["risk_assessment"]

    risk = risk_info["risk_level"]

    retrieval = result["retrieval_result"]

    st.divider()

    st.header("📊 Analysis Results")

    # Category and risk
    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Category",
            result["category"]
        )

    with col2:

        st.metric(
            "Risk Level",
            risk
        )

    st.markdown("**Risk Reason**")

    st.write(risk_info["reason"])

    # Risk indicator
    if risk == "High":

        st.error(
            "High Risk — Immediate human review recommended."
        )

    elif risk == "Medium":

        st.warning(
            "Medium Risk — Support team review recommended."
        )

    elif risk == "Low":

        st.success(
            "Low Risk — Standard support review."
        )

    else:

        st.info(
            "Human Review Required — Insufficient confidence."
        )

    # Resolution documents
    with st.expander("📄 Retrieved Resolution Documents"):

        if retrieval["resolutions"]:

            for item in retrieval["resolutions"]:

                st.markdown(
                    f"**{item['document_id']}**"
                )

                st.caption(
                    f"Similarity: {item['similarity']:.4f}"
                )

                st.write(item["resolution"])

                st.divider()

        else:

            st.write("No resolution documents retrieved.")

    # Policy documents
    with st.expander("📚 Retrieved Policy Documents"):

        if retrieval["policies"]:

            for item in retrieval["policies"]:

                st.markdown(
                    f"**Source:** {item['source']}"
                )

                st.caption(
                    f"Similarity: {item['similarity']:.4f}"
                )

                st.markdown(item["policy"])

                st.divider()

        else:

            st.write("No relevant policy documents retrieved.")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI-Powered Banking Customer Support System | "
    "All suggested actions require appropriate human review."
)
