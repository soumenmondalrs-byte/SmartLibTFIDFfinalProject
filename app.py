from datetime import datetime
import json
import os
import time
import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# ==========================================
# ০. GOOGLE APPS SCRIPT WEB APP URL (এখানে আপনার লিংক বসান)
# ==========================================
GOOGLE_SCRIPT_URL = "https://script.google.com/macros/s/AKfycbwHYYGj1-qkUYjDunPi7r38H7cHbFS-vkGxpQYqIfx6q-Cai1PELkO4TeBD_mUDBRum6Q/exec"  # উদাহরণ: "https://script.google.com/macros/s/AKfycbwHYYGj1-qkUYjDunPi7r38H7cHbFS-vkGxpQYqIfx6q-Cai1PELkO4TeBD_mUDBRum6Q/exec"

# ==========================================
# ১. পেজ কনফিগারেশন ও সেশন স্টেট ইনিশিয়ালাইজেশন
# ==========================================
st.set_page_config(
    page_title="SmartLib PhD: Personalized IR & Information Assimilation",
    page_icon="📚",
    layout="wide",
)

default_states = {
    "stage": "consent",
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
    "admin_authenticated": False,
}

for key, val in default_states.items():
  if key not in st.session_state:
    st.session_state[key] = val


# ==========================================
# ২. GOOGLE SHEET ও LOCAL CSV-তে ডেটা পাঠানোর ফাংশন
# ==========================================
def save_record_permanently(record_dict, sheet_name, local_csv_filename):
  # ক. লোকাল CSV ব্যাকআপ সেভ
  df_new = pd.DataFrame([record_dict])
  if os.path.exists(local_csv_filename):
    df_new.to_csv(
        local_csv_filename,
        mode="a",
        header=False,
        index=False,
        encoding="utf-8-sig",
    )
  else:
    df_new.to_csv(
        local_csv_filename,
        mode="w",
        header=True,
        index=False,
        encoding="utf-8-sig",
    )

  # খ. Google Sheet-এ পাঠানো (Permanent Cloud Storage)
  if GOOGLE_SCRIPT_URL.strip():
    payload = {
        "sheet_name": sheet_name,
        "headers": list(record_dict.keys()),
        "row_data": [str(v) for v in record_dict.values()],
    }
    try:
      resp = requests.post(GOOGLE_SCRIPT_URL.strip(), json=payload, timeout=15)
      if resp.status_code == 200:
        return True, "Google Sheet-এ স্থায়ীভাবে সংরক্ষিত হয়েছে!"
      else:
        return False, f"Google Sheet HTTP ত্রুটি: {resp.status_code}"
    except Exception as e:
      return False, f"Google Sheet সংযোগ ত্রুটি: {e}"
  else:
    return (
        False,
        "GOOGLE_SCRIPT_URL ফাঁকা থাকায় শুধুমাত্র লোকাল CSV-তে সেভ হয়েছে।",
    )


# ==========================================
# ৩. সরাসরি documents.csv ডেটাসেট লোড করা
# ==========================================
@st.cache_data
def load_corpus():
  if not os.path.exists("documents.csv"):
    st.error(
        "❌ 'documents.csv' ফাইলটি ফোল্ডারে পাওয়া যায়নি! অনুগ্রহ করে আপনার"
        " GitHub রিপোজিটরি বা প্রোজেক্ট ফোল্ডারে 'documents.csv' ফাইলটি আপলোড"
        " করুন।"
    )
    st.stop()
  df = pd.read_csv("documents.csv")
  df = df.fillna("")
  return df


df_docs = load_corpus()


# ==========================================
# ৪. LAYER 2: RETRIEVAL & RE-RANKING ENGINE
# ==========================================
def retrieve_documents(query, df, is_personalized, user_profile):
  if not query.strip():
    return df.copy()

  corpus_text = (
      df["title_en"].astype(str)
      + " "
      + df["keywords"].astype(str)
      + " "
      + df["sub_topic"].astype(str)
      + " "
      + df["abstract_en"].astype(str)
  ).tolist()

  vectorizer = TfidfVectorizer(stop_words="english")
  tfidf_matrix = vectorizer.fit_transform(corpus_text + [query])
  cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

  results = df.copy()
  results["base_score"] = cosine_sim

  results = results[results["base_score"] > 0.01].copy()
  if results.empty:
    results = df.copy()
    results["base_score"] = 0.1

  # Group A (Control Group) -> প্রথাগত TF-IDF র‍্যাঙ্কিং
  if not is_personalized:
    results["final_score"] = results["base_score"]
    return results.sort_values(by="final_score", ascending=False)

  # Group B (Experimental Group) -> User Profile অনুযায়ী Re-ranking
  u_level = user_profile.get("knowledge_level", "Beginner")
  u_goal = user_profile.get("info_need", "Learning / Conceptual Understanding")
  u_interest = user_profile.get("preferred_subtopic", "All")

  level_map = {"Beginner": "Easy", "Intermediate": "Moderate", "Advanced": "Hard"}
  target_complexity = level_map.get(u_level, "Easy")

  boosts = []
  for _, row in results.iterrows():
    boost = 0.0
    if row["complexity_level"] == target_complexity:
      boost += 0.35
    elif (u_level == "Beginner" and row["complexity_level"] == "Moderate") or (
        u_level == "Advanced" and row["complexity_level"] == "Moderate"
    ):
      boost += 0.15

    if (
        u_interest != "All"
        and u_interest.lower() in str(row["sub_topic"]).lower()
    ):
      boost += 0.20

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
# ৫. সাইডবার: রিসার্চ কন্ট্রোল ও এডমিন প্যানেল
# ==========================================
with st.sidebar:
  st.title("🔬 SmartLib PhD Control")
  st.caption(
      "Integrating User Modelling & Personalization to Optimize Information"
      " Assimilation"
  )
  st.divider()

  # Google Sheet সংযোগ স্ট্যাটাস
  if GOOGLE_SCRIPT_URL.strip():
    st.success("☁️ Google Sheet Cloud Sync: **Active**")
  else:
    st.warning("☁️ Google Sheet URL: **Not Set**")

  if st.session_state.participant_id:
    st.info(
        f"**Participant:** {st.session_state.participant_id}\n\n"
        f"**Group:** {st.session_state.group}"
    )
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
  # গবেষকের জন্য Admin Panel
  with st.expander(
      "🔐 Researcher / Admin Panel",
      expanded=st.session_state.admin_authenticated,
  ):
    if not st.session_state.admin_authenticated:
      admin_pass = st.text_input(
          "Admin Password", type="password", key="admin_pwd_input"
      )
      if st.button("🔓 Unlock Admin Panel", use_container_width=True):
        if admin_pass.strip() == "phd2026":
          st.session_state.admin_authenticated = True
          st.rerun()
        else:
          st.error("❌ ভুল পাসওয়ার্ড! সঠিক পাসওয়ার্ড: phd2026")
    else:
      st.success("✅ Admin Mode Active")
      st.write(f"Loaded Corpus: **{len(df_docs)} documents**")

      has_main = os.path.exists("experiment_logs.csv")
      has_ret = os.path.exists("retention_logs.csv")

      if has_main:
        df_main = pd.read_csv("experiment_logs.csv")
        st.write(f"Session Main Logs: **{len(df_main)} rows**")
        st.download_button(
            label="📥 Download Main Logs (CSV)",
            data=df_main.to_csv(index=False, encoding="utf-8-sig"),
            file_name="SmartLib_Main_Experiment_Logs.csv",
            mime="text/csv",
            use_container_width=True,
        )

      if has_ret:
        df_ret = pd.read_csv("retention_logs.csv")
        st.write(f"Session Retention Logs: **{len(df_ret)} rows**")
        st.download_button(
            label="📥 Download Retention Logs (CSV)",
            data=df_ret.to_csv(index=False, encoding="utf-8-sig"),
            file_name="SmartLib_24h_Retention_Logs.csv",
            mime="text/csv",
            use_container_width=True,
        )

      if not has_main and not has_ret:
        st.caption(
            "বর্তমান সেশনে লোকাল CSV নেই (সব ডেটা সরাসরি আপনার Google Sheet-এ"
            " জমা হচ্ছে)।"
        )

      if st.button("🔒 Lock Admin Panel", use_container_width=True):
        st.session_state.admin_authenticated = False
        st.rerun()


# ==========================================
# ৬. প্রধান নেভিগেশন ট্যাব (Phase 1 vs Phase 2)
# ==========================================
main_tab, retention_tab = st.tabs([
    "🧪 Phase 1: Main Experiment (Pre-Test, Search & Post-Test)",
    "⏳ Phase 2: 24-Hour Retention Test (মনে রাখার ক্ষমতা যাচাই)",
])


# ==============================================================================
# TAB 1: PHASE 1 - MAIN EXPERIMENT
# ==============================================================================
with main_tab:
  if st.session_state.stage == "consent":
    st.header("ধাপ ১: গবেষণা পরিচিতি ও সম্মতিপত্র (Informed Consent)")
    st.markdown("""
        এই গবেষণাটি তথ্য অনুসন্ধান ব্যবস্থায় (Information Retrieval System) **User Modelling এবং Personalization**-এর মাধ্যমে ব্যবহারকারীর **তথ্য আত্তীকরণ (Information Assimilation)** কতটা উন্নত হয় তা যাচাই করার জন্য পরিচালিত হচ্ছে।
        * আপনার সকল তথ্য ও সার্চ লগ সম্পূর্ণ গোপন (Anonymized) রাখা হবে এবং শুধুমাত্র একাডেমিক গবেষণার কাজে ব্যবহৃত হবে।
        * প্রথম ধাপটি শেষ করতে প্রায় **১৫–২০ মিনিট** সময় লাগবে এবং **২৪ ঘণ্টা পর** দ্বিতীয় ট্যাবে গিয়ে একটি সংক্ষিপ্ত Retention Test দিতে হবে।
        """)

    col1, col2 = st.columns(2)
    with col1:
      p_id = st.text_input(
          "অংশগ্রহণকারীর আইডি / রোল নম্বর (Participant ID)*",
          placeholder="যেমন: P_001",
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

  elif st.session_state.stage == "search":
    is_personalized = "Group B" in st.session_state.group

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
        st.subheader(
            "🔍 Traditional Information Retrieval System (Group A Mode)"
        )
        st.caption(
            "প্রথাগত কীওয়ার্ড-ভিত্তিক সার্চ সিস্টেম (Standard TF-IDF Retrieval)।"
        )

    with col_done:
      if st.button("✅ পড়া শেষ? Post-Test দিন", type="primary"):
        if (
            st.session_state.active_doc_id
            and st.session_state.active_doc_start
        ):
          elapsed = round(time.time() - st.session_state.active_doc_start, 2)
          prev = st.session_state.doc_open_times.get(
              st.session_state.active_doc_id, 0
          )
          st.session_state.doc_open_times[st.session_state.active_doc_id] = (
              round(prev + elapsed, 2)
          )
        st.session_state.stage = "posttest"
        st.rerun()

    c_search, c_btn = st.columns([5, 1])
    with c_search:
      user_query = st.text_input(
          "আপনার সার্চ কুয়েরি লিখুন (Search Query):",
          placeholder=(
              "যেমন: AI student learning performance, ChatGPT tutoring,"
              " automated grading..."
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

    results_df = retrieve_documents(
        user_query, df_docs, is_personalized, st.session_state.user_profile
    )

    st.write(
        f"**মোট ফলাফল:** {len(results_df)}টি ডকুমেন্ট পাওয়া গেছে | **আপনার"
        f" পঠিত ডকুমেন্ট সংখ্যা:** {len(set(st.session_state.clicked_docs))}টি"
    )
    st.divider()

    col_list, col_reader = st.columns([1.2, 1.8])

    with col_list:
      st.markdown("### 📄 সার্চ ফলাফল (Search Results)")
      for idx, row in results_df.head(15).iterrows():
        with st.container(border=True):
          st.markdown(f"**{row['title_en']}**")
          st.caption(f"👤 {row['authors_year']} | 🏷️ {row['sub_topic']}")

          if is_personalized:
            c_badge1, c_badge2 = st.columns(2)
            c_badge1.markdown(
                f"📊 Complexity: **`{row['complexity_level']}`**"
            )
            c_badge2.markdown(
                f"⏱️ Read Time: **`{row['estimated_read_time']} min`**"
            )

          if st.button(
              "📖 পড়ুন (Read Document)", key=f"btn_{row['doc_id']}"
          ):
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

            st.session_state.active_doc_id = row["doc_id"]
            st.session_state.active_doc_start = time.time()
            st.session_state.clicked_docs.append(row["doc_id"])
            st.rerun()

    with col_reader:
      st.markdown("### 🧠 ডকুমেন্ট ভিউয়ার (Document Reader)")
      if st.session_state.active_doc_id:
        doc = df_docs[df_docs["doc_id"] == st.session_state.active_doc_id].iloc[
            0
        ]
        with st.container(border=True):
          st.subheader(doc["title_en"])
          st.caption(
              f"ID: {doc['doc_id']} | Authors: {doc['authors_year']} | Source:"
              f" {doc['source_db']}"
          )

          if not is_personalized:
            st.markdown("#### Abstract")
            st.write(doc["abstract_en"])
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
                  + str(doc["easy_explanation_en"])
              )
              st.markdown("**Key Takeaways (মূল পয়েন্টসমূহ):**")
              st.text(str(doc["key_points"]))

            with tabs[1]:
              st.info(
                  "**বাংলা সারসংক্ষেপ (Bengali Assimilation Aid):**\n\n"
                  + str(doc["bengali_summary"])
              )

            with tabs[2]:
              st.markdown("**Methodology Brief (গবেষণা পদ্ধতি):**")
              st.write(str(doc["methodology_brief"]))
              st.markdown("**Key Findings (প্রধান ফলাফল):**")
              st.write(str(doc["key_findings"]))

            with tabs[3]:
              if doc["image_url"]:
                st.image(
                    str(doc["image_url"]),
                    caption=str(doc["image_caption"]),
                    width=400,
                )
              else:
                st.write("এই ডকুমেন্টের জন্য কোনো ভিজ্যুয়াল সংযুক্ত নেই।")

            with tabs[4]:
              st.write(str(doc["abstract_en"]))
      else:
        st.info(
            "👈 বাম পাশের সার্চ রেজাল্ট থেকে যেকোনো একটি ডকুমেন্টের **'পড়ুন"
            " (Read Document)'** বাটনে ক্লিক করুন।"
        )

  elif st.session_state.stage == "posttest":
    st.header(
        "ধাপ ৪: তথ্য আত্তীকরণ মূল্যায়ন (Post-Test & Assimilation Measurement)"
    )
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
          "গ. গবেষণার ফলাফল অনুযায়ী, এআই ব্যবহারের ফলে শিক্ষার্থীদের কগনিটিভ"
          " লোডের (Cognitive Load) কী পরিবর্তন হয়?",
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
          " (AI) কীভাবে শিক্ষার্থীদের শেখার মান ও একাডেমিক ফলাফল উন্নত করতে"
          " পারে? (ন্যূনতম ৩–৪ বাক্যে লিখুন)*",
          height=130,
      )

      st.divider()
      st.subheader(
          "৩. সিস্টেম ব্যবহারযোগ্যতা ও সন্তুষ্টি (User Satisfaction - 5-Point"
          " Likert Scale)"
      )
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
          "৩. তথ্য পড়ার সময় আপনার মানসিক চাপ বা ক্লান্তি কতটা কম ছিল? (1 ="
          " অনেক চাপ ছিল, 5 = একদমই চাপ ছিল না)",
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
              "docs_clicked_sequence": " -> ".join(
                  st.session_state.clicked_docs
              ),
              "total_reading_time_sec": total_time_spent,
              "understanding_score": u_score,
              "synthesis_word_count": len(synthesis_text.split()),
              "synthesis_response": synthesis_text.strip(),
              "sat_ease_of_use": sat_ease,
              "sat_assimilation_help": sat_assimilation,
              "sat_low_cognitive_load": sat_cognitive,
              "qualitative_feedback": open_feedback,
          }

          with st.spinner("আপনার ডেটা সংরক্ষণ করা হচ্ছে..."):
            gs_ok, gs_msg = save_record_permanently(
                record, "Main_Experiment", "experiment_logs.csv"
            )

          st.session_state.last_record = record
          st.session_state.gs_status = (gs_ok, gs_msg)
          st.session_state.stage = "complete"
          st.rerun()

  elif st.session_state.stage == "complete":
    st.balloons()
    st.success(
        "🎉 অভিনন্দন! প্রথম ধাপের (Phase 1) অংশগ্রহণ সফলভাবে সম্পন্ন হয়েছে।"
    )

    gs_ok, gs_msg = st.session_state.get("gs_status", (False, ""))
    if gs_ok:
      st.info(f"☁️ {gs_msg}")
    else:
      st.warning(f"⚠️ {gs_msg}")

    st.warning(
        "⏰ **গুরুত্বপূর্ণ নির্দেশনা:** আগামীকাল (২৪ ঘণ্টা পর) পুনরায় এই লিংকে"
        " এসে উপরের **'⏳ Phase 2: 24-Hour Retention Test'** ট্যাবে ক্লিক করে"
        " আপনার **Participant ID** দিয়ে ২ মিনিটের একটি সংক্ষিপ্ত কুইজ দেবেন।"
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
        file_name=f"{rec['participant_id']}_phase1_response.csv",
        mime="text/csv",
    )

    if st.button("🔄 পরবর্তী অংশগ্রহণকারীর জন্য নতুন সেশন শুরু করুন"):
      for key in default_states:
        if key != "admin_authenticated":
          st.session_state[key] = default_states[key]
      st.rerun()


# ==============================================================================
# TAB 2: PHASE 2 - 24-HOUR RETENTION TEST
# ==============================================================================
with retention_tab:
  st.header("⏳ ২৪ ঘণ্টা পরের স্মৃতি ও তথ্য ধারণ পরীক্ষা (24-Hour Retention Test)")
  st.markdown("""
    গতকাল আপনি **SmartLib PhD** সিস্টেমে যে ডকুমেন্টগুলো পড়েছিলেন, সেগুলোর মূল ধারণাগুলো আপনার কতটুকু মনে আছে তা যাচাই করার জন্য এই সংক্ষিপ্ত পরীক্ষাটি নেওয়া হচ্ছে।
    * অনুগ্রহ করে কোনো বই বা ইন্টারনেট না দেখে আপনার স্মৃতি থেকে উত্তর দিন।
    """)

  with st.form("retention_form"):
    r_pid = st.text_input(
        "আপনার পূর্বের Participant ID লিখুন (যেমন: P_001)*",
        value=st.session_state.participant_id,
    )
    r_group = st.selectbox(
        "গতকাল আপনি কোন গ্রুপে ছিলেন?*",
        [
            "Group B (Experimental - Personalized IR)",
            "Group A (Control - Traditional IR)",
        ],
    )

    st.divider()
    st.subheader("স্মৃতি যাচাই প্রশ্নাবলি (Retention Questions)")

    rq1 = st.radio(
        "১. অ্যাডাপ্টিভ ইন্টেলিজেন্ট টিউটরিং সিস্টেম (ITS) শিক্ষার্থীদের পড়াশোনার"
        " কঠিনতা কীভাবে নিয়ন্ত্রণ করে?",
        [
            "শিক্ষার্থীর বর্তমান জ্ঞানের স্তর (Knowledge State) ট্র্যাক করে"
            " স্বয়ংক্রিয়ভাবে সহজ বা কঠিন কনটেন্ট দেখায়",
            "সব শিক্ষার্থীকে শুধু ভিডিও লেকচার দেখায়",
            "শিক্ষার্থীদের পরীক্ষার নম্বর কমিয়ে দেয়",
        ],
        index=None,
    )

    rq2 = st.radio(
        "২. জেনারেটিভ এআই (Generative AI) কীভাবে শিক্ষার্থীদের একাডেমিক"
        " পারফরম্যান্স উন্নত করে?",
        [
            "জটিল বিষয়গুলো সহজ ভাষায় ও ধাপে ধাপে ব্যাখ্যা করে ব্যক্তিগত"
            " টিউটরের মতো কাজ করে",
            "শিক্ষার্থীদের হয়ে সম্পূর্ণ থিসিস লিখে জমা দিয়ে দেয়",
            "ক্লাসের উপস্থিতি স্বয়ংক্রিয়ভাবে বাড়িয়ে দেয়",
        ],
        index=None,
    )

    rq3 = st.radio(
        "৩. ফরমেটিভ অ্যাসেসমেন্টে (Formative Assessment) এআই-ভিত্তিক গ্রেডিং"
        " টুলের প্রধান সুবিধা কী ছিল?",
        [
            "লেখা জমা দেওয়ার সাথে সাথেই ভুল সংশোধনের তাৎক্ষণিক ফিডব্যাক পাওয়া",
            "শিক্ষকদের পরিবর্তে রোবট দিয়ে ক্লাস নেওয়া",
            "লাইব্রেরির বইয়ের সংখ্যা কমানো",
        ],
        index=None,
    )

    rq4 = st.radio(
        "৪. পার্সোনালাইজড ইনফরমেশন রিট্রিভাল সিস্টেমে সহজ সারসংক্ষেপ ও"
        " ভিজ্যুয়াল যুক্ত করলে শিক্ষার্থীর মস্তিষ্কের ওপর কী প্রভাব পড়ে?",
        [
            "Extraneous Cognitive Load (অপ্রয়োজনীয় মানসিক চাপ) কমে এবং তথ্য"
            " দীর্ঘস্থায়ীভাবে মনে থাকে",
            "মস্তিষ্কের ক্লান্তি বেড়ে যায়",
            "তথ্য মনে রাখার ক্ষমতা কমে যায়",
        ],
        index=None,
    )

    r_recall_text = st.text_area(
        "৫. মুক্ত স্মৃতিচারণ (Free Recall): গতকাল পঠিত আর্টিকেলগুলো থেকে আপনার"
        " মনে থাকা ২–৩টি মূল তথ্য বা ফলাফল সংক্ষেপে লিখুন*",
        height=110,
    )

    submit_retention = st.form_submit_button(
        "Retention Test জমা দিন ✅", type="primary"
    )

    if submit_retention:
      if (
          not r_pid.strip()
          or None in [rq1, rq2, rq3, rq4]
          or len(r_recall_text.strip()) < 15
      ):
        st.error(
            "অনুগ্রহ করে Participant ID দিন, ৪টি প্রশ্নেরই উত্তর দিন এবং মুক্ত"
            " স্মৃতিচারণ বক্সে অন্তত ২টি বাক্য লিখুন।"
        )
      else:
        r_score = 0
        if (
            rq1
            == "শিক্ষার্থীর বর্তমান জ্ঞানের স্তর (Knowledge State) ট্র্যাক করে"
            " স্বয়ংক্রিয়ভাবে সহজ বা কঠিন কনটেন্ট দেখায়"
        ):
          r_score += 1
        if (
            rq2
            == "জটিল বিষয়গুলো সহজ ভাষায় ও ধাপে ধাপে ব্যাখ্যা করে ব্যক্তিগত"
            " টিউটরের মতো কাজ করে"
        ):
          r_score += 1
        if (
            rq3
            == "লেখা জমা দেওয়ার সাথে সাথেই ভুল সংশোধনের তাৎক্ষণিক ফিডব্যাক"
            " পাওয়া"
        ):
          r_score += 1
        if (
            rq4
            == "Extraneous Cognitive Load (অপ্রয়োজনীয় মানসিক চাপ) কমে এবং তথ্য"
            " দীর্ঘস্থায়ীভাবে মনে থাকে"
        ):
          r_score += 1

        ret_record = {
            "retention_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "participant_id": r_pid.strip(),
            "retention_group": r_group,
            "retention_score": r_score,
            "retention_max_score": 4,
            "free_recall_word_count": len(r_recall_text.split()),
            "free_recall_response": r_recall_text.strip(),
        }

        with st.spinner("Retention Test ডেটা Google Sheet-এ সেভ হচ্ছে..."):
          gs_ok, gs_msg = save_record_permanently(
              ret_record, "Retention_Test", "retention_logs.csv"
          )

        st.balloons()
        st.success(
            f"🎉 ধন্যবাদ {r_pid.strip()}! আপনার ২৪ ঘণ্টা পরের Retention Test"
            f" সফলভাবে জমা হয়েছে। আপনার স্কোর: **{r_score} / 4**"
        )
        if gs_ok:
          st.info(f"☁️ {gs_msg}")
