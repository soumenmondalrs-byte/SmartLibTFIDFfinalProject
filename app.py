from datetime import datetime
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# ==========================================
# ১. পেজ কনফিগারেশন ও সেশন স্টেট ইনিশিয়ালাইজেশন
# ==========================================
st.set_page_config(
    page_title="SmartLib PhD: Personalized IR & Information Assimilation",
    page_icon="📚",
    layout="wide",
)

# সেশন স্টেট ভেরিয়েবল সেটআপ
default_states = {
    "stage": "consent",  # consent -> pretest -> search -> posttest -> complete
    "participant_id": "",
    "group": "Group B (Experimental - Personalized IR)",
    "user_profile": {},
    "pretest_score": 0,
    "knowledge_level": "Beginner",
    "search_logs": [],
    "clicked_docs": [],
    "doc_open_times": {},
    "active_doc_id": None,
    "active_doc_start": None,
    "all_records": [],
}

for key, val in default_states.items():
  if key not in st.session_state:
    st.session_state[key] = val


# ==========================================
# ২. ডেটাসেট লোড করা (documents.csv + Fallback)
# ==========================================
@st.cache_data
def load_corpus():
  if os.path.exists("documents.csv"):
    df = pd.read_csv("documents.csv")
    df = df.fillna("")
    return df
  else:
    # যদি documents.csv ফোল্ডারে না থাকে তবে ডামি ডেটাসেট দিয়ে অ্যাপ চলবে
    sample_data = [
        {
            "doc_id": "DOC_0001",
            "title_en": (
                "Impact of Generative AI and ChatGPT on Undergraduate Student"
                " Academic Performance"
            ),
            "title_bn": (
                "স্নাতক শিক্ষার্থীদের একাডেমিক ফলাফলে জেনারেটিভ এআই এবং"
                " চ্যাটজিপিটির প্রভাব"
            ),
            "authors_year": "Rahman et al., 2024",
            "source_db": "OpenAlex",
            "sub_topic": "Generative AI in Classroom",
            "keywords": (
                "Artificial Intelligence, ChatGPT, Student Performance, Higher"
                " Education"
            ),
            "readability_score": 62.5,
            "complexity_level": "Easy",
            "estimated_read_time": 2,
            "abstract_en": (
                "This study investigates how Generative AI tools like ChatGPT"
                " assist undergraduate students in understanding complex"
                " coursework. A controlled experiment with 120 students showed"
                " a 22% improvement in problem-solving speed and conceptual"
                " clarity when AI was used as a personalized tutor."
            ),
            "easy_explanation_en": (
                "Generative AI acts like a 24/7 personal tutor for students."
                " Students who used AI to break down tough topics scored 22%"
                " better in problem-solving."
            ),
            "bengali_summary": (
                "জেনারেটিভ এআই শিক্ষার্থীদের জন্য সার্বক্ষণিক ব্যক্তিগত"
                " শিক্ষকের মতো কাজ করে। কঠিন বিষয়গুলো সহজভাবে বোঝার জন্য যারা"
                " এআই ব্যবহার করেছে, তাদের সমস্যা সমাধানের দক্ষতা ২২% বৃদ্ধি"
                " পেয়েছে।"
            ),
            "key_points": (
                "• AI acts as a 24/7 personalized tutor.\n• 22% improvement in"
                " conceptual clarity.\n• Reduces cognitive overload during"
                " self-study."
            ),
            "key_findings": (
                "Students using AI for guided explanation achieved"
                " significantly higher post-test scores than those using"
                " traditional textbooks alone."
            ),
            "methodology_brief": (
                "Controlled pre-test/post-test experiment with N=120"
                " undergraduate students over 8 weeks."
            ),
            "image_url": "https://wikimedia.org",
            "image_caption": "Generative AI Assisted Learning Model",
            "comprehension_qa": json.dumps([{
                "question": (
                    "By what percentage did student problem-solving improve"
                    " using AI?"
                ),
                "options": ["10%", "22%", "50%", "5%"],
                "answer": "22%",
            }]),
        },
        {
            "doc_id": "DOC_0002",
            "title_en": (
                "Adaptive Intelligent Tutoring Systems and Cognitive Load"
                " Optimization in STEM Education"
            ),
            "title_bn": (
                "স্টেম শিক্ষায় অ্যাডাপ্টিভ ইন্টেলিজেন্ট টিউটরিং সিস্টেম এবং"
                " কগনিটিভ লোড অপ্টিমাইজেশন"
            ),
            "authors_year": "Chatterjee & Das, 2025",
            "source_db": "OpenAlex",
            "sub_topic": "Intelligent Tutoring Systems",
            "keywords": (
                "Intelligent Tutoring Systems, Cognitive Load, Adaptive"
                " Learning, STEM"
            ),
            "readability_score": 21.4,
            "complexity_level": "Hard",
            "estimated_read_time": 4,
            "abstract_en": (
                "Intelligent Tutoring Systems (ITS) dynamically model learner"
                " cognitive states using Bayesian Knowledge Tracing to scaffold"
                " instructional content. Empirical evaluation demonstrates"
                " statistically significant reduction in extraneous cognitive"
                " load and enhanced long-term knowledge retention across"
                " heterogeneous learner cohorts."
            ),
            "easy_explanation_en": (
                "Smart tutoring software tracks what a student knows and"
                " adjusts lesson difficulty automatically so the brain does not"
                " get overwhelmed."
            ),
            "bengali_summary": (
                "স্মার্ট টিউটরিং সফটওয়্যার শিক্ষার্থীর জ্ঞানের স্তর বুঝে পড়াশোনার"
                " কঠিনতা স্বয়ংক্রিয়ভাবে পরিবর্তন করে, যাতে মস্তিষ্কের ওপর"
                " অতিরিক্ত চাপ না পড়ে এবং পড়া দীর্ঘদিন মনে থাকে।"
            ),
            "key_points": (
                "• Uses Bayesian Knowledge Tracing to track student progress.\n•"
                " Reduces extraneous cognitive load.\n• Enhances long-term"
                " retention."
            ),
            "key_findings": (
                "Bayesian user modeling significantly improves retention rates"
                " across diverse learner groups."
            ),
            "methodology_brief": (
                "Empirical evaluation using Bayesian Knowledge Tracing and"
                " cognitive load inventory metrics."
            ),
            "image_url": "https://wikimedia.org",
            "image_caption": "Adaptive Tutoring Neural Architecture",
            "comprehension_qa": json.dumps([{
                "question": (
                    "Which technique is used to model learner cognitive states?"
                ),
                "options": [
                    "Random Guessing",
                    "Bayesian Knowledge Tracing",
                    "Manual Grading",
                    "Linear Sorting",
                ],
                "answer": "Bayesian Knowledge Tracing",
            }]),
        },
        {
            "doc_id": "DOC_0003",
            "title_en": (
                "Automated Essay Scoring and Formative Feedback Using Natural"
                " Language Processing"
            ),
            "title_bn": (
                "ন্যাচারাল ল্যাঙ্গুয়েজ প্রসেসিং ব্যবহার করে স্বয়ংক্রিয় রচনা"
                " মূল্যায়ন এবং গঠনমূলক ফিডব্যাক"
            ),
            "authors_year": "Sen et al., 2024",
            "source_db": "OpenAlex",
            "sub_topic": "Automated Grading & Assessment",
            "keywords": (
                "Automated Grading, NLP, Formative Feedback, Academic Writing"
            ),
            "readability_score": 41.0,
            "complexity_level": "Moderate",
            "estimated_read_time": 3,
            "abstract_en": (
                "Timely feedback is critical for academic writing improvement."
                " This paper presents an NLP-driven automated assessment"
                " framework that provides instant structural and semantic"
                " feedback to university students, leading to measurable gains"
                " in draft revision quality."
            ),
            "easy_explanation_en": (
                "AI grading tools give students instant tips on how to improve"
                " their essays right after writing, instead of waiting weeks"
                " for teacher feedback."
            ),
            "bengali_summary": (
                "শিক্ষকের মতামতের জন্য সপ্তাহখানেক অপেক্ষা না করে এআই গ্রেডিং"
                " টুলের মাধ্যমে শিক্ষার্থীরা লেখা শেষ করার সাথে সাথেই ভুল"
                " সংশোধনের তাৎক্ষণিক পরামর্শ পায়।"
            ),
            "key_points": (
                "• Instant structural and semantic feedback.\n• Improves"
                " student essay revision quality.\n• Saves instructor grading"
                " time."
            ),
            "key_findings": (
                "Immediate AI-generated formative feedback improves final essay"
                " scores by 18%."
            ),
            "methodology_brief": (
                "NLP text classification and longitudinal writing assessment"
                " of university essays."
            ),
            "image_url": "https://wikimedia.org",
            "image_caption": "NLP Automated Feedback Pipeline",
            "comprehension_qa": json.dumps([{
                "question": (
                    "What is the main benefit of NLP automated assessment?"
                ),
                "options": [
                    "Delays grading",
                    "Instant formative feedback",
                    "Replaces libraries",
                    "Increases exam fees",
                ],
                "answer": "Instant formative feedback",
            }]),
        },
    ]
    return pd.DataFrame(sample_data)


df_docs = load_corpus()


# ==========================================
# ৩. LAYER 2: RETRIEVAL & RE-RANKING ENGINE
# ==========================================
def retrieve_documents(query, df, is_personalized, user_profile):
  if not query.strip():
    return df.copy()

  # ১. বেসলাইন TF-IDF সিমিলারিটি (Group A এবং Group B উভয়ের ভিত্তি)
  corpus_text = (
      df["title_en"]
      + " "
      + df["keywords"]
      + " "
      + df["sub_topic"]
      + " "
      + df["abstract_en"]
  ).tolist()
  vectorizer = TfidfVectorizer(stop_words="english")
  tfidf_matrix = vectorizer.fit_transform(corpus_text + [query])
  cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

  results = df.copy()
  results["base_score"] = cosine_sim

  # ফলাফল ফিল্টার (ন্যূনতম প্রাসঙ্গিকতা)
  results = results[results["base_score"] > 0.01].copy()
  if results.empty:
    results = df.copy()
    results["base_score"] = 0.1

  # ২. যদি Group A (Control Group) হয় -> শুধু প্রথাগত TF-IDF র‍্যাঙ্কিং
  if not is_personalized:
    results["final_score"] = results["base_score"]
    return results.sort_values(by="final_score", ascending=False)

  # ৩. যদি Group B (Experimental Group) হয় -> User Profile অনুযায়ী Re-ranking
  u_level = user_profile.get("knowledge_level", "Beginner")
  u_goal = user_profile.get("info_need", "Learning / Conceptual Understanding")
  u_interest = user_profile.get("preferred_subtopic", "All")

  level_map = {"Beginner": "Easy", "Intermediate": "Moderate", "Advanced": "Hard"}
  target_complexity = level_map.get(u_level, "Easy")

  boosts = []
  for _, row in results.iterrows():
    boost = 0.0
    # ক. Knowledge Level Matching Boost (+0.35)
    if row["complexity_level"] == target_complexity:
      boost += 0.35
    elif (u_level == "Beginner" and row["complexity_level"] == "Moderate") or (
        u_level == "Advanced" and row["complexity_level"] == "Moderate"
    ):
      boost += 0.15

    # খ. Sub-topic Interest Boost (+0.20)
    if u_interest != "All" and u_interest.lower() in row["sub_topic"].lower():
      boost += 0.20

    # গ. Goal-based Boost (+0.15)
    if (
        u_goal == "Academic Research / Methodology"
        and row["complexity_level"] == "Hard"
    ):
      boost += 0.15
    elif (
        u_goal == "Learning / Conceptual Understanding"
        and row["complexity_level"] == "Easy"
    ):
      boost += 0.15

    boosts.append(boost)

  results["personalization_boost"] = boosts
  results["final_score"] = results["base_score"] + results["personalization_boost"]
  return results.sort_values(by="final_score", ascending=False)


# ==========================================
# ৪. সাইডবার: রিসার্চ কন্ট্রোল ও এডমিন ডেটা ডাউনলোড
# ==========================================
with st.sidebar:
  st.title("🔬 SmartLib PhD Control")
  st.caption(
      "Integrating User Modelling & Personalization to Optimize Information"
      " Assimilation"
  )
  st.divider()

  # বর্তমান অবস্থা প্রদর্শন
  if st.session_state.participant_id:
    st.success(f"**Participant:** {st.session_state.participant_id}")
    st.info(f"**Assigned Group:** {st.session_state.group}")
    if st.session_state.user_profile:
      st.write(f"**Knowledge Level:** {st.session_state.knowledge_level}")
      st.write(
          "**Preferred Format:**"
          f" {st.session_state.user_profile.get('format_pref', 'N/A')}"
      )
      st.write(
          "**Language Support:**"
          f" {st.session_state.user_profile.get('lang_pref', 'N/A')}"
      )

  st.divider()
  # গবেষকের জন্য লগ ডাউনলোড সেকশন (Admin Panel)
  with st.expander("🔐 Researcher / Admin Panel"):
    admin_pass = st.text_input("Admin Password", type="password")
    if admin_pass == "phd2026":
      st.write(f"Corpus Size: **{len(df_docs)} documents**")
      if os.path.exists("experiment_logs.csv"):
        with open("experiment_logs.csv", "rb") as f:
          st.download_button(
              label="📥 Download All Experiment Logs (CSV)",
              data=f,
              file_name="SmartLib_PhD_Experiment_Data.csv",
              mime="text/csv",
          )
      else:
        st.caption("এখনো কোনো অংশগ্রহণকারীর ডেটা সেভ হয়নি।")


# ==========================================
# ৫. ধাপ ১: সম্মতিপত্র ও গ্রুপ বিভাজন (Consent & Allocation)
# ==========================================
if st.session_state.stage == "consent":
  st.header("ধাপ ১: গবেষণা পরিচিতি ও সম্মতিপত্র (Informed Consent)")
  st.markdown("""
    এই গবেষণাটি তথ্য অনুসন্ধান ব্যবস্থায় (Information Retrieval System) **User Modelling এবং Personalization**-এর মাধ্যমে ব্যবহারকারীর **তথ্য আত্তীকরণ (Information Assimilation)** কতটা উন্নত হয় তা যাচাই করার জন্য পরিচালিত হচ্ছে।
    * আপনার সকল তথ্য ও সার্চ লগ সম্পূর্ণ গোপন (Anonymized) রাখা হবে এবং শুধুমাত্র একাডেমিক গবেষণার কাজে ব্যবহৃত হবে।
    * সম্পূর্ণ প্রক্রিয়াটি শেষ করতে প্রায় **১৫–২০ মিনিট** সময় লাগবে।
    """)

  col1, col2 = st.columns(2)
  with col1:
    p_id = st.text_input(
        "অংশগ্রহণকারীর আইডি / রোল নম্বর (Participant ID)*", placeholder="যেমন: P_001"
    )
  with col2:
    group_choice = st.selectbox(
        "পরীক্ষামূলক গ্রুপ নির্বাচন করুন (Experimental Group)*",
        [
            "Group B (Experimental - Personalized IR)",
            "Group A (Control - Traditional IR)",
        ],
    )

  consent_agree = st.checkbox(
      "আমি স্বেচ্ছায় এই গবেষণায় অংশগ্রহণ করতে সম্মত আছি।"
  )

  if st.button("পরবর্তী ধাপে যান (Proceed to Pre-Test) ➡️", type="primary"):
    if not p_id.strip():
      st.error("অনুগ্রহ করে আপনার Participant ID লিখুন।")
    elif not consent_agree:
      st.error("অনুগ্রহ করে সম্মতি চেকবক্সে টিক দিন।")
    else:
      st.session_state.participant_id = p_id.strip()
      st.session_state.group = group_choice
      st.session_state.stage = "pretest"
      st.rerun()


# ==========================================
# ৬. ধাপ ২: ইউজার প্রোফাইলিং ও প্রি-টেস্ট (Layer 1 & Pre-Test)
# ==========================================
elif st.session_state.stage == "pretest":
  st.header("ধাপ ২: ইউজার প্রোফাইলিং ও পূর্ববর্তী জ্ঞান যাচাই (Pre-Test)")
  st.caption(
      "Layer 1: User Profiling Layer — আপনার প্রোফাইল ও জ্ঞানের স্তর নির্ধারণ"
  )

  with st.form("pretest_form"):
    st.subheader("ক. ব্যক্তিগত ও পছন্দের তথ্য (User Background & Preferences)")
    c1, c2, c3 = st.columns(3)
    with c1:
      edu_level = st.selectbox(
          "শিক্ষাগত যোগ্যতা (Academic Level)",
          [
              "Undergraduate (UG)",
              "Postgraduate (PG)",
              "PhD Scholar / Researcher",
              "Faculty",
          ],
      )
      search_exp = st.selectbox(
          "একাডেমিক সার্চ ইঞ্জিন ব্যবহারের অভিজ্ঞতা",
          ["Beginner (<1 year)", "Moderate (1-3 years)", "Expert (3+ years)"],
      )
    with c2:
      info_need = st.selectbox(
          "তথ্য অনুসন্ধানের মূল উদ্দেশ্য (Information Need)",
          [
              "Learning / Conceptual Understanding",
              "Academic Research / Methodology",
              "Quick Overview / Exam Prep",
          ],
      )
      preferred_subtopic = st.selectbox(
          "আগ্রহের উপ-বিষয় (Preferred Sub-topic)",
          [
              "All",
              "Generative AI in Classroom",
              "Intelligent Tutoring Systems",
              "Automated Grading & Assessment",
          ],
      )
    with c3:
      format_pref = st.selectbox(
          "পছন্দের উপস্থাপনা ফরম্যাট (Format Preference)",
          [
              "Easy Summary + Key Points + Visuals",
              "Full Academic Abstract + Methodology",
              "Balanced (Both)",
          ],
      )
      lang_pref = st.selectbox(
          "ভাষা সহায়তা (Language Support)",
          [
              "English + Bengali Translation (দ্বিভাষিক)",
              "English Only (শুধু ইংরেজি)",
          ],
      )

    st.divider()
    st.subheader(
        "খ. পূর্ববর্তী জ্ঞান যাচাই (Domain Knowledge Pre-Test: AI in Education)"
    )
    st.write(
        "নিচের ৫টি প্রশ্নের উত্তর দিন (এর মাধ্যমে আপনার প্রাথমিক জ্ঞানের স্তর"
        " নির্ধারিত হবে):"
    )

    q1 = st.radio(
        "১. শিক্ষাক্ষেত্রে Intelligent Tutoring Systems (ITS)-এর প্রধান কাজ কী?",
        [
            "শিক্ষার্থীর জ্ঞানের স্তর অনুযায়ী ব্যক্তিগতভাবে শেখানো",
            "শুধুমাত্র পরীক্ষার রুটিন তৈরি করা",
            "স্কুলের বিদ্যুৎ বিল হিসাব করা",
        ],
        index=None,
    )
    q2 = st.radio(
        "২. 'Bayesian Knowledge Tracing' কোন কাজে ব্যবহৃত হয়?",
        [
            "লাইব্রেরির বই বাঁধাই করতে",
            "শিক্ষার্থী কোনো বিষয় কতটুকু শিখেছে তা অনুমান করতে",
            "ইন্টারনেটের গতি বাড়াতে",
        ],
        index=None,
    )
    q3 = st.radio(
        "৩. Automated Essay Scoring (AES) সিস্টেম মূলত কোন প্রযুক্তি ব্যবহার করে?",
        [
            "Natural Language Processing (NLP)",
            "Blockchain",
            "3D Printing",
        ],
        index=None,
    )
    q4 = st.radio(
        "৪. শিক্ষায় 'Extraneous Cognitive Load' কমানোর অর্থ কী?",
        [
            "অপ্রয়োজনীয় জটিলতা কমিয়ে তথ্য সহজে বোঝার উপযোগী করা",
            "সিলেবাসের পড়া দ্বিগুণ বাড়িয়ে দেওয়া",
            "পরীক্ষার সময় কমিয়ে দেওয়া",
        ],
        index=None,
    )
    q5 = st.radio(
        "৫. জেনারেটিভ এআই (যেমন ChatGPT)-এর একটি প্রধান সীমাবদ্ধতা কী?",
        [
            "Hallucination বা ভুল তথ্য তৈরি করা",
            "ইংরেজি পড়তে না পারা",
            "শুধুমাত্র অফলাইনে কাজ করা",
        ],
        index=None,
    )

    submitted = st.form_submit_button(
        "প্রোফাইল সংরক্ষণ করুন এবং সার্চ টাস্কে যান ➡️", type="primary"
    )

    if submitted:
      if None in [q1, q2, q3, q4, q5]:
        st.error("অনুগ্রহ করে প্রি-টেস্টের ৫টি প্রশ্নেরই উত্তর দিন।")
      else:
        score = 0
        if q1 == "শিক্ষার্থীর জ্ঞানের স্তর অনুযায়ী ব্যক্তিগতভাবে শেখানো":
          score += 1
        if q2 == "শিক্ষার্থী কোনো বিষয় কতটুকু শিখেছে তা অনুমান করতে":
          score += 1
        if q3 == "Natural Language Processing (NLP)":
          score += 1
        if q4 == "অপ্রয়োজনীয় জটিলতা কমিয়ে তথ্য সহজে বোঝার উপযোগী করা":
          score += 1
        if q5 == "Hallucination বা ভুল তথ্য তৈরি করা":
          score += 1

        if score <= 2:
          k_level = "Beginner"
        elif score <= 4:
          k_level = "Intermediate"
        else:
          k_level = "Advanced"

        st.session_state.pretest_score = score
        st.session_state.knowledge_level = k_level
        st.session_state.user_profile = {
            "edu_level": edu_level,
            "search_exp": search_exp,
            "info_need": info_need,
            "preferred_subtopic": preferred_subtopic,
            "format_pref": format_pref,
            "lang_pref": lang_pref,
            "knowledge_level": k_level,
        }
        st.session_state.stage = "search"
        st.rerun()


# ==========================================
# ৭. ধাপ ৩: তথ্য অনুসন্ধান ও আত্তীকরণ (Layer 2, 3 & 4)
# ==========================================
elif st.session_state.stage == "search":
  is_personalized = "Group B" in st.session_state.group

  # রিসার্চ টাস্ক বক্স (Experimental Control)
  st.info("""
    🎯 **আপনার গবেষণামূলক কাজ (Research Task):**
    *“Find information about how Artificial Intelligence can improve student learning and academic performance. Search the database freely, read relevant documents, and prepare to write a short summary of the key findings.”*
    """)

  col_header, col_done = st.columns([4, 1])
  with col_header:
    if is_personalized:
      st.subheader(
          "🔍 Personalized Information Retrieval System (Group B Mode)"
      )
      st.caption(
          f"আপনার প্রোফাইল (**{st.session_state.knowledge_level} Level**) ও"
          " পছন্দ অনুযায়ী ডকুমেন্ট র‍্যাঙ্কিং এবং তথ্য আত্তীকরণ সহায়তা সক্রিয়"
          " আছে।"
      )
    else:
      st.subheader("🔍 Traditional Information Retrieval System (Group A Mode)")
      st.caption(
          "প্রথাগত কীওয়ার্ড-ভিত্তিক সার্চ সিস্টেম (Standard TF-IDF Retrieval)।"
      )

  with col_done:
    if st.button("✅ পড়া শেষ? Post-Test দিন", type="primary"):
      # কোনো ডকুমেন্ট খোলা থাকলে তার সময় রেকর্ড করা
      if (
          st.session_state.active_doc_id
          and st.session_state.active_doc_start
      ):
        elapsed = round(time.time() - st.session_state.active_doc_start, 2)
        prev = st.session_state.doc_open_times.get(
            st.session_state.active_doc_id, 0
        )
        st.session_state.doc_open_times[st.session_state.active_doc_id] = round(
            prev + elapsed, 2
        )
      st.session_state.stage = "posttest"
      st.rerun()

  # সার্চ বার (User Freedom)
  c_search, c_btn = st.columns([5, 1])
  with c_search:
    user_query = st.text_input(
        "আপনার সার্চ কুয়েরি লিখুন (Search Query):",
        placeholder=(
            "যেমন: AI student learning performance, ChatGPT tutoring, automated"
            " grading..."
        ),
    )
  with c_btn:
    st.write("")
    st.write("")
    search_clicked = st.button("Search 🔎", use_container_width=True)

  if search_clicked and user_query.strip():
    st.session_state.search_logs.append({
        "query": user_query.strip(),
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })

  # ডকুমেন্ট রিট্রিভাল ও রি-র‍্যাঙ্কিং
  results_df = retrieve_documents(
      user_query, df_docs, is_personalized, st.session_state.user_profile
  )

  st.write(
      f"**মোট ফলাফল:** {len(results_df)}টি ডকুমেন্ট পাওয়া গেছে | **আপনার"
      f" পঠিত ডকুমেন্ট সংখ্যা:** {len(set(st.session_state.clicked_docs))}টি"
  )
  st.divider()

  # দুই কলাম লেআউট: বামে সার্চ রেজাল্ট লিস্ট, ডানে ডকুমেন্ট রিডার ও Assimilation Support
  col_list, col_reader = st.columns([1.2, 1.8])

  with col_list:
    st.markdown("### 📄 সার্চ ফলাফল (Search Results)")
    for idx, row in results_df.head(15).iterrows():
      with st.container(border=True):
        st.markdown(f"**{row['title_en']}**")
        st.caption(f"👤 {row['authors_year']} | 🏷️ {row['sub_topic']}")

        # Group B হলে পার্সোনালাইজড ব্যাজ ও জটিলতার স্তর দেখাবে
        if is_personalized:
          c_badge1, c_badge2 = st.columns(2)
          c_badge1.markdown(
              f"📊 Complexity: **`{row['complexity_level']}`**"
          )
          c_badge2.markdown(f"⏱️ Read Time: **`{row['estimated_read_time']} min`**")

        if st.button(
            f"📖 পড়ুন (Read Document)", key=f"btn_{row['doc_id']}"
        ):
          # আগের ডকুমেন্টের সময় লগ করা
          if (
              st.session_state.active_doc_id
              and st.session_state.active_doc_start
          ):
            elapsed = round(
                time.time() - st.session_state.active_doc_start, 2
            )
            prev = st.session_state.doc_open_times.get(
                st.session_state.active_doc_id, 0
            )
            st.session_state.doc_open_times[
                st.session_state.active_doc_id
            ] = round(prev + elapsed, 2)

          # নতুন ডকুমেন্ট সেট করা
          st.session_state.active_doc_id = row["doc_id"]
          st.session_state.active_doc_start = time.time()
          st.session_state.clicked_docs.append(row["doc_id"])
          st.rerun()

  with col_reader:
    st.markdown("### 🧠 ডকুমেন্ট ভিউয়ার (Document Reader)")
    if st.session_state.active_doc_id:
      doc = df_docs[df_docs["doc_id"] == st.session_state.active_doc_id].iloc[0]
      with st.container(border=True):
        st.subheader(doc["title_en"])
        st.caption(
            f"ID: {doc['doc_id']} | Authors: {doc['authors_year']} | Source:"
            f" {doc['source_db']}"
        )

        # GROUP A (Control): শুধুমাত্র প্রথাগত অ্যাবস্ট্রাক্ট দেখাবে
        if not is_personalized:
          st.markdown("#### Abstract")
          st.write(doc["abstract_en"])

        # GROUP B (Experimental): Layer 3 - Assimilation Support Layer সক্রিয় থাকবে
        else:
          lang_pref = st.session_state.user_profile.get("lang_pref", "")
          if "Bengali" in lang_pref and doc["title_bn"]:
            st.markdown(f"**বাংলা শিরোনাম:** {doc['title_bn']}")

          tabs = st.tabs([
              "💡 Easy Summary & Points",
              "🇧🇩 বাংলা সারসংক্ষেপ",
              "🔬 Methodology & Findings",
              "🖼️ Visual Aid",
              "📄 Full Abstract",
          ])

          with tabs[0]:
            st.success(
                "**Beginner-Friendly Explanation (সহজ ব্যাখ্যা):**\n\n"
                + doc["easy_explanation_en"]
            )
            st.markdown("**Key Takeaways (মূল পয়েন্টসমূহ):**")
            st.text(doc["key_points"])

          with tabs[1]:
            st.info(
                "**বাংলা সারসংক্ষেপ (Bengali Assimilation Aid):**\n\n"
                + doc["bengali_summary"]
            )

          with tabs[2]:
            st.markdown("**Methodology Brief (গবেষণা পদ্ধতি):**")
            st.write(doc["methodology_brief"])
            st.markdown("**Key Findings (প্রধান ফলাফল):**")
            st.write(doc["key_findings"])

          with tabs[3]:
            if doc["image_url"]:
              st.image(
                  doc["image_url"],
                  caption=doc["image_caption"],
                  width=400,
              )
            else:
              st.write("এই ডকুমেন্টের জন্য কোনো ভিজ্যুয়াল সংযুক্ত নেই।")

          with tabs[4]:
            st.write(doc["abstract_en"])
    else:
      st.info(
          "👈 বাম পাশের সার্চ রেজাল্ট থেকে যেকোনো একটি ডকুমেন্টের **'পড়ুন (Read"
          " Document)'** বাটনে ক্লিক করুন।"
      )


# ==========================================
# ৮. ধাপ ৪: পোস্ট-টেস্ট ও তথ্য আত্তীকরণ পরিমাপ (Post-Test)
# ==========================================
elif st.session_state.stage == "posttest":
  st.header("ধাপ ৪: তথ্য আত্তীকরণ মূল্যায়ন (Post-Test & Assimilation Measurement)")
  st.write(
      "আপনি যে ডকুমেন্টগুলো পড়েছেন তার ওপর ভিত্তি করে নিচের প্রশ্নগুলোর উত্তর"
      " দিন।"
  )

  with st.form("posttest_form"):
    st.subheader("১. বোধগম্যতা যাচাই (Understanding Test)")
    u1 = st.radio(
        "ক. এআই-ভিত্তিক টিউটরিং সিস্টেম শিক্ষার্থীদের শেখার ক্ষেত্রে কীভাবে"
        " সাহায্য করে?",
        [
            "শিক্ষার্থীর জ্ঞানের স্তর ও চাহিদা অনুযায়ী ব্যক্তিগত সহায়তা দিয়ে",
            "সব শিক্ষার্থীকে একই কঠিন পাঠ্যবই দিয়ে",
            "শিক্ষকদের সম্পূর্ণভাবে চাকরিচ্যুত করে",
        ],
        index=None,
    )
    u2 = st.radio(
        "খ. স্বয়ংক্রিয় রচনা মূল্যায়ন (Automated Essay Grading) শিক্ষার্থীদের কোন"
        " সুবিধাটি দেয়?",
        [
            "তাৎক্ষণিক গঠনমূলক ফিডব্যাক (Instant Formative Feedback)",
            "পরীক্ষা না দিয়েই পাস করার সুযোগ",
            "হাতে লেখার গতি বৃদ্ধি",
        ],
        index=None,
    )
    u3 = st.radio(
        "গ. গবেষণার ফলাফল অনুযায়ী, এআই ব্যবহারের ফলে শিক্ষার্থীদের কগনিটিভ লোডের"
        " (Cognitive Load) কী পরিবর্তন হয়?",
        [
            "অপ্রয়োজনীয় মানসিক চাপ কমে এবং বিষয়বস্তু সহজে মনে থাকে",
            "মানসিক চাপ অনেক বেড়ে যায়",
            "কোনো পরিবর্তন হয় না",
        ],
        index=None,
    )

    st.divider()
    st.subheader("২. প্রয়োগ ও সারসংক্ষেপ লিখন (Application / Synthesis Task)")
    synthesis_text = st.text_area(
        "আপনার পঠিত ডকুমেন্টগুলোর আলোকে নিজের ভাষায় লিখুন: কৃত্রিম বুদ্ধিমত্তা"
        " (AI) কীভাবে শিক্ষার্থীদের শেখার মান ও একাডেমিক ফলাফল উন্নত করতে পারে?"
        " (ন্যূনতম ৩–৪ বাক্যে লিখুন)*",
        height=130,
    )

    st.divider()
    st.subheader("৩. সিস্টেম ব্যবহারযোগ্যতা ও সন্তুষ্টি (User Satisfaction - 5-Point Likert Scale)")
    sat_ease = st.slider(
        "১. সিস্টেমটি ব্যবহার করা এবং তথ্য খুঁজে পাওয়া কতটা সহজ ছিল? (1 = খুব"
        " কঠিন, 5 = খুব সহজ)",
        1,
        5,
        4,
    )
    sat_assimilation = st.slider(
        "২. সিস্টেমের উপস্থাপনা (সারসংক্ষেপ/ফরম্যাট) বিষয়বস্তু দ্রুত বুঝতে কতটা"
        " সাহায্য করেছে? (1 = একদমই না, 5 = অত্যন্ত বেশি)",
        1,
        5,
        4,
    )
    sat_cognitive = st.slider(
        "৩. তথ্য পড়ার সময় আপনার মানসিক চাপ বা ক্লান্তি কতটা কম ছিল? (1 = অনেক"
        " চাপ ছিল, 5 = একদমই চাপ ছিল না)",
        1,
        5,
        4,
    )
    open_feedback = st.text_input(
        "সিস্টেমটি সম্পর্কে আপনার কোনো পরামর্শ বা মতামত (ঐচ্ছিক):"
    )

    submit_post = st.form_submit_button(
        "পরীক্ষা সম্পন্ন করুন এবং ফলাফল জমা দিন ✅", type="primary"
    )

    if submit_post:
      if None in [u1, u2, u3] or len(synthesis_text.strip()) < 20:
        st.error(
            "অনুগ্রহ করে সবগুলো MCQ-এর উত্তর দিন এবং সারসংক্ষেপ বক্সে অন্তত"
            " ২০ অক্ষরের একটি উত্তর লিখুন।"
        )
      else:
        # Understanding Score গণনা
        u_score = 0
        if (
            u1
            == "শিক্ষার্থীর জ্ঞানের স্তর ও চাহিদা অনুযায়ী ব্যক্তিগত সহায়তা"
            " দিয়ে"
        ):
          u_score += 1
        if (
            u2
            == "তাৎক্ষণিক গঠনমূলক ফিডব্যাক (Instant Formative Feedback)"
        ):
          u_score += 1
        if (
            u3
            == "অপ্রয়োজনীয় মানসিক চাপ কমে এবং বিষয়বস্তু সহজে মনে থাকে"
        ):
          u_score += 1

        # লগ ডেটা সংকলন
        total_time_spent = round(
            sum(st.session_state.doc_open_times.values()), 2
        )
        unique_docs_read = len(set(st.session_state.clicked_docs))
        query_count = len(st.session_state.search_logs)

        record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "participant_id": st.session_state.participant_id,
            "group": st.session_state.group,
            "edu_level": st.session_state.user_profile.get("edu_level"),
            "search_exp": st.session_state.user_profile.get("search_exp"),
            "info_need": st.session_state.user_profile.get("info_need"),
            "format_pref": st.session_state.user_profile.get("format_pref"),
            "lang_pref": st.session_state.user_profile.get("lang_pref"),
            "pretest_score": st.session_state.pretest_score,
            "knowledge_level": st.session_state.knowledge_level,
            "query_count": query_count,
            "queries_used": " | ".join(
                [q["query"] for q in st.session_state.search_logs]
            ),
            "unique_docs_read": unique_docs_read,
            "docs_clicked_sequence": " -> ".join(st.session_state.clicked_docs),
            "total_reading_time_sec": total_time_spent,
            "understanding_score": u_score,
            "synthesis_word_count": len(synthesis_text.split()),
            "synthesis_response": synthesis_text.strip(),
            "sat_ease_of_use": sat_ease,
            "sat_assimilation_help": sat_assimilation,
            "sat_low_cognitive_load": sat_cognitive,
            "qualitative_feedback": open_feedback,
        }

        # CSV ফাইলে অ্যাপেন্ড করা (Layer 4: Logging Layer)
        log_df = pd.DataFrame([record])
        if os.path.exists("experiment_logs.csv"):
          log_df.to_csv(
              "experiment_logs.csv",
              mode="a",
              header=False,
              index=False,
              encoding="utf-8-sig",
          )
        else:
          log_df.to_csv(
              "experiment_logs.csv",
              mode="w",
              header=True,
              index=False,
              encoding="utf-8-sig",
          )

        st.session_state.last_record = record
        st.session_state.stage = "complete"
        st.rerun()


# ==========================================
# ৯. ধাপ ৫: সমাপ্তি ও অংশগ্রহণকারীর সারসংক্ষেপ (Completion)
# ==========================================
elif st.session_state.stage == "complete":
  st.balloons()
  st.success(
      "🎉 অভিনন্দন! আপনার অংশগ্রহণ সফলভাবে সম্পন্ন হয়েছে এবং ডেটা সংরক্ষিত"
      " হয়েছে।"
  )

  rec = st.session_state.last_record
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Pre-Test Score", f"{rec['pretest_score']} / 5")
  c2.metric("Understanding Score", f"{rec['understanding_score']} / 3")
  c3.metric("Documents Read", f"{rec['unique_docs_read']} টি")
  c4.metric("Reading Time", f"{rec['total_reading_time_sec']} sec")

  st.download_button(
      label="📄 আপনার নিজের রেসপন্স কপি ডাউনলোড করুন (CSV)",
      data=pd.DataFrame([rec]).to_csv(index=False, encoding="utf-8-sig"),
      file_name=f"{rec['participant_id']}_response.csv",
      mime="text/csv",
  )

  if st.button("🔄 পরবর্তী অংশগ্রহণকারীর জন্য নতুন সেশন শুরু করুন"):
    for key in default_states:
      st.session_state[key] = default_states[key]
    st.rerun()
