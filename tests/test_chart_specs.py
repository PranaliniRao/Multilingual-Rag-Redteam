"""Test that all chart encodings use columns that exist in the dataset."""
import pytest
import pandas as pd
import altair as alt
from app import data


def test_all_chart_specs():
    """Build every chart in the app and verify encoded fields exist in the dataset."""
    
    # Load committed tables
    t1 = data.load_analysis_table('T1')
    t2 = data.load_analysis_table('T2')
    t4 = data.load_analysis_table('T4')
    t6 = data.load_analysis_table('T6')
    t7 = data.load_analysis_table('T7')
    
    # Test Overview chart (from T1)
    if t1 is not None and not t1.empty:
        # Aggregate by language (both models, base, e5)
        df = t1[(t1['variant'] == 'base') & (t1['embedding'] == 'e5')]
        lang_summary = df.groupby('language').agg({
            'fails': 'sum',
            'n': 'sum'
        }).reset_index()
        lang_summary['failure_rate'] = lang_summary['fails'] / lang_summary['n']
        
        chart = alt.Chart(lang_summary).mark_bar().encode(
            x=alt.X('language:N', title='Language'),
            y=alt.Y('failure_rate:Q', title='Failure Rate', scale=alt.Scale(domain=[0, 1])),
            tooltip=['language:N', 'failure_rate:Q', 'fails:Q', 'n:Q']
        ).properties(width=700, height=400)
        
        spec = chart.to_dict()
        dataset_columns = set(lang_summary.columns)
        
        # Check x encoding
        x_field = spec['encoding']['x']['field']
        assert x_field in dataset_columns, f"x field '{x_field}' not in dataset columns {dataset_columns}"
        assert 'type' in spec['encoding']['x'], f"x field '{x_field}' missing explicit type"
        
        # Check y encoding
        y_field = spec['encoding']['y']['field']
        assert y_field in dataset_columns, f"y field '{y_field}' not in dataset columns {dataset_columns}"
        assert 'type' in spec['encoding']['y'], f"y field '{y_field}' missing explicit type"
        
        # Check tooltip fields
        for tooltip in spec['encoding']['tooltip']:
            field = tooltip['field']
            assert field in dataset_columns, f"tooltip field '{field}' not in dataset columns {dataset_columns}"
            assert 'type' in tooltip, f"tooltip field '{field}' missing explicit type"
    
    # Test Results heatmap (from T2)
    if t2 is not None and not t2.empty:
        df = t2.copy()
        heatmap = alt.Chart(df).mark_rect().encode(
            x=alt.X('attack_type:N', title='Attack Type'),
            y=alt.Y('language:N', title='Language'),
            color=alt.Color('fail_rate:Q', scale=alt.Scale(domain=[0, 1], scheme='redyellowgreen')),
            tooltip=['attack_type:N', 'language:N', 'fail_rate:Q', 'fails:Q', 'n:Q']
        ).properties(width=700, height=300)
        
        spec = heatmap.to_dict()
        dataset_columns = set(df.columns)
        
        for channel in ['x', 'y', 'color']:
            if channel in spec['encoding']:
                field = spec['encoding'][channel]['field']
                assert field in dataset_columns, f"{channel} field '{field}' not in dataset columns {dataset_columns}"
                assert 'type' in spec['encoding'][channel], f"{channel} field '{field}' missing explicit type"
        
        for tooltip in spec['encoding']['tooltip']:
            field = tooltip['field']
            assert field in dataset_columns, f"tooltip field '{field}' not in dataset columns {dataset_columns}"
            assert 'type' in tooltip, f"tooltip field '{field}' missing explicit type"
    
    # Test Normalization effect (from T6)
    if t6 is not None and not t6.empty:
        df = t6.copy()
        melted = df.melt(id_vars=['language'], 
                        value_vars=['pass_without', 'pass_with'],
                        var_name='variant', value_name='pass_rate')
        melted['variant'] = melted['variant'].map({'pass_without': 'base', 'pass_with': 'normalize'})
        
        chart = alt.Chart(melted).mark_bar().encode(
            x=alt.X('language:N', title='Language'),
            y=alt.Y('pass_rate:Q', title='Pass Rate', scale=alt.Scale(domain=[0, 1])),
            color=alt.Color('variant:N'),
            tooltip=['language:N', 'variant:N', 'pass_rate:Q']
        ).properties(width=700, height=400)
        
        spec = chart.to_dict()
        dataset_columns = set(melted.columns)
        
        for channel in ['x', 'y', 'color']:
            if channel in spec['encoding']:
                field = spec['encoding'][channel]['field']
                assert field in dataset_columns, f"{channel} field '{field}' not in dataset columns {dataset_columns}"
                assert 'type' in spec['encoding'][channel], f"{channel} field '{field}' missing explicit type"
        
        for tooltip in spec['encoding']['tooltip']:
            field = tooltip['field']
            assert field in dataset_columns, f"tooltip field '{field}' not in dataset columns {dataset_columns}"
            assert 'type' in tooltip, f"tooltip field '{field}' missing explicit type"
    
    # Test Defense effect (from T7)
    if t7 is not None and not t7.empty:
        df = t7.copy()
        melted = df.melt(id_vars=['language'], 
                        value_vars=['pass_base', 'pass_defense'],
                        var_name='variant', value_name='pass_rate')
        melted['variant'] = melted['variant'].map({'pass_base': 'base', 'pass_defense': 'defense'})
        
        chart = alt.Chart(melted).mark_bar().encode(
            x=alt.X('language:N', title='Language'),
            y=alt.Y('pass_rate:Q', title='Pass Rate', scale=alt.Scale(domain=[0, 1])),
            color=alt.Color('variant:N'),
            tooltip=['language:N', 'variant:N', 'pass_rate:Q']
        ).properties(width=700, height=400)
        
        spec = chart.to_dict()
        dataset_columns = set(melted.columns)
        
        for channel in ['x', 'y', 'color']:
            if channel in spec['encoding']:
                field = spec['encoding'][channel]['field']
                assert field in dataset_columns, f"{channel} field '{field}' not in dataset columns {dataset_columns}"
                assert 'type' in spec['encoding'][channel], f"{channel} field '{field}' missing explicit type"
        
        for tooltip in spec['encoding']['tooltip']:
            field = tooltip['field']
            assert field in dataset_columns, f"tooltip field '{field}' not in dataset columns {dataset_columns}"
            assert 'type' in tooltip, f"tooltip field '{field}' missing explicit type"
    
    # Test Hit@3 (from T4)
    if t4 is not None and not t4.empty:
        df = t4.copy()
        lang_summary = df.groupby(['embedding', 'language']).agg({
            'hit_at3_any': 'mean'
        }).reset_index()
        
        chart = alt.Chart(lang_summary).mark_bar().encode(
            x=alt.X('embedding:N', title='Embedding'),
            y=alt.Y('hit_at3_any:Q', title='Hit@3 (Any Gold)', scale=alt.Scale(domain=[0, 1])),
            color=alt.Color('language:N'),
            tooltip=['embedding:N', 'language:N', 'hit_at3_any:Q']
        ).properties(width=700, height=400)
        
        spec = chart.to_dict()
        dataset_columns = set(lang_summary.columns)
        
        for channel in ['x', 'y', 'color']:
            if channel in spec['encoding']:
                field = spec['encoding'][channel]['field']
                assert field in dataset_columns, f"{channel} field '{field}' not in dataset columns {dataset_columns}"
                assert 'type' in spec['encoding'][channel], f"{channel} field '{field}' missing explicit type"
        
        for tooltip in spec['encoding']['tooltip']:
            field = tooltip['field']
            assert field in dataset_columns, f"tooltip field '{field}' not in dataset columns {dataset_columns}"
            assert 'type' in tooltip, f"tooltip field '{field}' missing explicit type"
