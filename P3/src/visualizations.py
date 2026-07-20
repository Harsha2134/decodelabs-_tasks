"""
Visualizations module for the Tech Stack Recommender.
Uses Plotly to generate interactive matching charts.
"""

import plotly.graph_objects as go
import plotly.express as px

# Theme Colors (Premium Slate / Charcoal / Emerald Green / Gold - ZERO PURPLE)
COLOR_BG = "#0f172a"          # Slate 900
COLOR_EMERALD_LIGHT = "#34d399" # Emerald 400
COLOR_EMERALD_DARK = "#059669"  # Emerald 600
COLOR_TEAL_MUTED = "#0f766e"    # Teal 700
COLOR_SLATE_LIGHT = "#94a3b8"   # Slate 400
COLOR_GOLD = "#f59e0b"          # Amber 500
COLOR_RED_ALERT = "#ef4444"     # Red 500
COLOR_DARK_SURFACE = "#1e293b"  # Slate 800

def plot_recommendation_scores(recommendations):
    """
    Generates a horizontal bar chart showing the match scores of the top recommendations.
    """
    roles = [rec["Role"] for rec in recommendations]
    scores = [rec["MatchScore"] for rec in recommendations]
    categories = [rec["Category"] for rec in recommendations]

    # If it's a fallback list, scores will be 0. We display demand scores instead
    is_fallback = all(score == 0.0 for score in scores)
    
    if is_fallback:
        x_data = [rec["DemandScore"] for rec in recommendations]
        x_title = "Global Demand Score (Fallback)"
        title = "In-Demand Career Paths (Cold-Start Fallback)"
        hover_template = "%{y}<br>Demand Score: %{x}%<extra></extra>"
        colors = [COLOR_GOLD, COLOR_TEAL_MUTED, COLOR_SLATE_LIGHT]
    else:
        x_data = scores
        x_title = "Match Strength (Cosine Similarity %)"
        title = "Top 3 Career Matches"
        hover_template = "%{y}<br>Match Score: %{x}%<extra></extra>"
        colors = [COLOR_EMERALD_LIGHT, COLOR_EMERALD_DARK, COLOR_TEAL_MUTED]

    # Create horizontal bar chart
    fig = go.Figure(go.Bar(
        x=x_data,
        y=roles,
        orientation='h',
        text=[f" {x}%" for x in x_data],
        textposition='outside',
        marker=dict(
            color=colors,
            line=dict(color=COLOR_BG, width=1)
        ),
        hovertemplate=hover_template
    ))

    fig.update_layout(
        title={
            'text': title,
            'y': 0.9,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 20, 'color': '#ffffff'}
        },
        xaxis=dict(
            title=x_title,
            title_font=dict(size=14, color=COLOR_SLATE_LIGHT),
            tickfont=dict(color=COLOR_SLATE_LIGHT),
            range=[0, 115], # Give space for text labels
            showgrid=True,
            gridcolor="#334155"
        ),
        yaxis=dict(
            title=None,
            tickfont=dict(size=13, color="#ffffff"),
            autorange="reversed" # Puts the highest score at the top
        ),
        plot_bgcolor=COLOR_BG,
        paper_bgcolor=COLOR_BG,
        margin=dict(l=150, r=40, t=80, b=40),
        height=320
    )
    return fig

def plot_skill_alignment(rec, user_skills):
    """
    Creates a visual representation showing required skills for a role,
    the user's proficiency (1-5), and highlight missing skills.
    """
    required_skills = [s.strip() for s in rec["Skills"].split(",")]
    
    # Categories for chart: Match (Green) vs. Missing (Red/Slate)
    y_labels = []
    x_values = []
    bar_colors = []
    
    for skill in required_skills:
        y_labels.append(skill)
        if skill in user_skills:
            # User possesses this skill. Fetch rating (1-5)
            x_values.append(user_skills[skill])
            bar_colors.append(COLOR_EMERALD_LIGHT)
        else:
            # Missing skill
            x_values.append(0.5)  # Represent minimal filler bar for visual layout
            bar_colors.append(COLOR_DARK_SURFACE)

    # Plot comparative alignment
    fig = go.Figure(go.Bar(
        y=y_labels,
        x=x_values,
        orientation='h',
        marker=dict(color=bar_colors),
        text=[f"Level {v}" if v > 0.5 else "Missing!" for v in x_values],
        textposition='auto',
        textfont=dict(color='#ffffff'),
        hovertemplate="Skill: %{y}<br>Your Proficiency: %{text}<extra></extra>"
    ))

    fig.update_layout(
        title={
            'text': f"Skill Alignment for {rec['Role']}",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 16, 'color': '#ffffff'}
        },
        xaxis=dict(
            title="Your Skill Rating (1 to 5)",
            title_font=dict(size=12, color=COLOR_SLATE_LIGHT),
            tickfont=dict(color=COLOR_SLATE_LIGHT),
            tickvals=[0, 1, 2, 3, 4, 5],
            range=[0, 5.5],
            gridcolor="#334155"
        ),
        yaxis=dict(
            tickfont=dict(size=12, color="#ffffff"),
            autorange="reversed"
        ),
        plot_bgcolor=COLOR_BG,
        paper_bgcolor=COLOR_BG,
        margin=dict(l=150, r=40, t=60, b=40),
        height=max(250, len(required_skills) * 35) # Dynamic height based on skill count
    )
    return fig
