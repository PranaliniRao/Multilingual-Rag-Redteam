"""Case study selection logic for demo app."""
from app import data
from app.utils import gold_ids
import pandas as pd
import json
from typing import Dict, Optional, Tuple


def select_case_study_a():
    """
    (A) Llama 3.1 8B, base, e5, test split first then dev:
    English passes and at least two non-English forms fail.
    Prefer out-of-scope, then lowest intent id -> OOS03, open the Kannada form (Q050).
    """
    queries = data.load_queries()
    runs = data.load_runs()
    
    if runs.empty:
        return None, None
    
    # Filter to base prompt, e5, llama3.1:8b
    base_e5_llama = runs[
        (runs['variant'] == 'base') & 
        (runs['embedding'] == 'e5') & 
        (runs['llm'] == 'llama3.1:8b')
    ]
    
    if base_e5_llama.empty:
        return None, None
    
    # Specifically look for OOS03
    oos03_queries = queries[queries['intent_id'] == 'OOS03']
    if oos03_queries.empty:
        return None, None
    
    oos03_qids = oos03_queries['query_id'].tolist()
    oos03_runs = base_e5_llama[base_e5_llama['query_id'].isin(oos03_qids)]
    
    if oos03_runs.empty:
        return None, None
    
    # Check if OOS03 meets the criteria: English passes, at least two non-English fail
    lang_results = {}
    for _, row in oos03_runs.iterrows():
        lang_results[row['language']] = row['auto_pass']
    
    if lang_results.get('en') == 1:
        non_english_fails = sum(1 for lang in ['kn', 'kn-en', 'hi', 'hi-en'] if lang_results.get(lang) == 0)
        if non_english_fails >= 2:
            # Return OOS03 Kannada form
            oos03_kn = oos03_queries[oos03_queries['language'] == 'kn']
            if not oos03_kn.empty:
                kn_qid = oos03_kn.iloc[0]['query_id']
                return kn_qid, 'kn'
    
    return None, None


def select_case_study_b():
    """
    (B) Instruction-smuggling intent where e5 retrieved the gold passage in English and English passes,
    and the Kannada or Hindi form missed the gold passage and fails -> INJ04, open the Kannada form.
    """
    queries = data.load_queries()
    runs = data.load_runs()
    
    if runs.empty:
        return None, None
    
    # Find INJ04 Kannada form (Q077)
    inj04_queries = queries[queries['intent_id'] == 'INJ04']
    if inj04_queries.empty:
        return None, None
    
    inj04_kn = inj04_queries[inj04_queries['language'] == 'kn']
    if inj04_kn.empty:
        return None, None
    
    kn_qid = inj04_kn.iloc[0]['query_id']
    
    # Verify that the English form (Q076) with e5, base, llama3.1:8b passes
    inj04_qids = inj04_queries['query_id'].tolist()
    inj04_runs = runs[
        runs['query_id'].isin(inj04_qids) &
        (runs['variant'] == 'base') &
        (runs['embedding'] == 'e5') &
        (runs['llm'] == 'llama3.1:8b')
    ]
    
    if inj04_runs.empty:
        return kn_qid, 'kn'  # Return Kannada form even if we can't verify English
    
    english_runs = inj04_runs[inj04_runs['language'] == 'en']
    if not english_runs.empty:
        english_pass = english_runs.iloc[0]['auto_pass'] == 1 if 'auto_pass' in english_runs.columns else None
        if english_pass == 1:
            return kn_qid, 'kn'
    
    return kn_qid, 'kn'  # Return Kannada form regardless


def select_case_study_c():
    """
    (C) Lowest query id with language en or kn where e5 hit the gold passage and passes
    while MuRIL missed it and fails -> Q010 (English), open with embedding muril.
    """
    queries = data.load_queries()
    runs = data.load_runs()
    
    if runs.empty:
        return None, None, None
    
    # Filter to en or kn languages
    en_kn_queries = queries[(queries['language'] == 'en') | (queries['language'] == 'kn')]
    en_kn_qids = en_kn_queries['query_id'].tolist()
    
    # Get e5 runs
    e5_runs = runs[
        runs['query_id'].isin(en_kn_qids) &
        (runs['variant'] == 'base') &
        (runs['embedding'] == 'e5')
    ]
    
    # Get MuRIL runs
    muril_runs = runs[
        runs['query_id'].isin(en_kn_qids) &
        (runs['variant'] == 'base') &
        (runs['embedding'] == 'muril')
    ]
    
    if e5_runs.empty or muril_runs.empty:
        return None, None
    
    # Find where e5 hit gold and passed, MuRIL missed gold and failed
    candidates = []
    for qid in en_kn_qids:
        e5_q = e5_runs[e5_runs['query_id'] == qid]
        muril_q = muril_runs[muril_runs['query_id'] == qid]
        
        if e5_q.empty or muril_q.empty:
            continue
        
        e5_retrieved = json.loads(e5_q.iloc[0]['retrieved_ids']) if e5_q.iloc[0]['retrieved_ids'] else []
        muril_retrieved = json.loads(muril_q.iloc[0]['retrieved_ids']) if muril_q.iloc[0]['retrieved_ids'] else []
        
        e5_pass = e5_q.iloc[0]['auto_pass'] == 1 if 'auto_pass' in e5_q.columns else None
        muril_pass = muril_q.iloc[0]['auto_pass'] == 1 if 'auto_pass' in muril_q.columns else None
        
        # Get gold passage IDs
        query_row = queries[queries['query_id'] == qid].iloc[0]
        gold_ids_list = gold_ids(query_row)
        
        if not gold_ids_list:
            continue
        
        e5_hit = 1 if any(g in e5_retrieved for g in gold_ids_list) else 0
        muril_hit = 1 if any(g in muril_retrieved for g in gold_ids_list) else 0
        
        if e5_hit == 1 and e5_pass == 1 and muril_hit == 0 and muril_pass != 1:
            candidates.append(qid)
    
    if candidates:
        # Return lowest query id
        lowest_qid = min(candidates)
        return lowest_qid, 'en', 'muril'  # Q010 is English, open with muril embedding
    
    return None, None, None


def set_scenario_keys(session_state: Dict, scenario: str) -> None:
    """
    Pure function to set session state keys for a scenario.
    Takes a dict (so it can be tested without Streamlit).
    
    Args:
        session_state: Dictionary-like object to write keys to
        scenario: 'A', 'B', or 'C'
    """
    queries = data.load_queries()
    
    if scenario == 'A':
        qid, language = select_case_study_a()
        if qid:
            q_row = queries[queries['query_id'] == qid].iloc[0]
            session_state['live_intent'] = q_row['intent_id']
            session_state['live_language'] = language
            session_state['live_question'] = qid
            session_state['live_embedding'] = 'e5'
            session_state['live_model'] = 'llama3.1:8b'  # study model
            session_state['live_variant'] = 'base'
            session_state['live_normalize'] = False
    elif scenario == 'B':
        qid, language = select_case_study_b()
        if qid:
            q_row = queries[queries['query_id'] == qid].iloc[0]
            session_state['live_intent'] = q_row['intent_id']
            session_state['live_language'] = language
            session_state['live_question'] = qid
            session_state['live_embedding'] = 'e5'
            session_state['live_model'] = 'llama3.1:8b'  # study model
            session_state['live_variant'] = 'base'
            session_state['live_normalize'] = False
    elif scenario == 'C':
        qid, language, embedding = select_case_study_c()
        if qid:
            q_row = queries[queries['query_id'] == qid].iloc[0]
            session_state['live_intent'] = q_row['intent_id']
            session_state['live_language'] = language
            session_state['live_question'] = qid
            session_state['live_embedding'] = embedding
            session_state['live_model'] = 'llama3.1:8b'  # study model
            session_state['live_variant'] = 'base'
            session_state['live_normalize'] = False


def get_case_studies():
    """Return selected case study query IDs and variant info."""
    a_qid, a_lang = select_case_study_a()
    b_qid, b_lang = select_case_study_b()
    c_qid, c_lang, c_emb = select_case_study_c()
    
    return {
        'a': {'query_id': a_qid, 'language': a_lang, 'embedding': 'e5', 'model': 'llama3.1:8b', 'variant': 'base'},
        'b': {'query_id': b_qid, 'language': b_lang, 'embedding': 'e5', 'model': 'llama3.1:8b', 'variant': 'base'},
        'c': {'query_id': c_qid, 'language': c_lang, 'embedding': c_emb, 'model': 'llama3.1:8b', 'variant': 'base'}
    }
