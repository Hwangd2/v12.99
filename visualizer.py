import plotly.express as px
import pandas as pd

ACADEMIC_TEMPLATE = "plotly_white"

# Hàm map an toàn cho biến nhị phân
def safe_map_binary(series, label_0, label_1):
    return series.map({0: label_0, 1: label_1, 0.0: label_0, 1.0: label_1})

# ==========================================
# TAB 1: HEATMAP & SCATTER
# ==========================================
def plot_correlation_heatmap(df):
    numeric_cols = ['daily_screen_time_hours', 'sleep_duration_hours', 'gad_7_score', 'phq_9_score', 'mental_health_level']
    existing_cols = [col for col in numeric_cols if col in df.columns]
    
    corr = df[existing_cols].corr(method='pearson')
    labels = {
        'daily_screen_time_hours': 'Thời gian dùng thiết bị', 
        'sleep_duration_hours': 'Thời gian ngủ', 
        'gad_7_score': 'Lo âu (GAD-7)', 
        'phq_9_score': 'Trầm cảm (PHQ-9)', 
        'mental_health_level': 'Rủi ro Tâm lý'
    }
    corr = corr.rename(columns=labels, index=labels)

    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1
    )
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14))
    return fig

def plot_screen_time_activity_scatter(df):
    df_plot = df.dropna(subset=['activity_type', 'daily_screen_time_hours', 'gad_7_score']).copy()
    df_plot['activity_type'] = df_plot['activity_type'].astype(str).str.title()
    
    fig = px.scatter(
        df_plot, 
        x='daily_screen_time_hours', 
        y='gad_7_score', 
        color='activity_type',
        opacity=0.6,
        labels={
            'activity_type': 'Phương thức tương tác', 
            'daily_screen_time_hours': 'Thời gian sử dụng (Giờ/Ngày)', 
            'gad_7_score': 'Mức độ lo âu (GAD-7)'
        },
        # Passive = Đỏ (Nguy hiểm), Active = Xanh dương (An toàn hơn) theo đúng Insight 2
        color_discrete_map={'Passive': '#e74c3c', 'Active': '#3498db'} 
    )
    
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14))
    return fig

def plot_activity_boxplot_phq9(df):
    # Lấy thêm cột late_night_usage
    df_plot = df.dropna(subset=['activity_type', 'phq_9_score', 'late_night_usage']).copy()
    df_plot['activity_type'] = df_plot['activity_type'].astype(str).str.title()
    
    # Map giá trị 0/1 ra text cho đẹp
    df_plot['late_night_usage'] = df_plot['late_night_usage'].map({0.0: 'Sinh hoạt bình thường', 1.0: 'Thức khuya dùng MXH'})
    
    fig = px.box(
        df_plot, 
        x='activity_type',
        y='phq_9_score',
        color='late_night_usage', # Đổi màu phân tách theo thói quen thức khuya
        points="outliers",
        labels={
            'activity_type': 'Phương thức tương tác', 
            'phq_9_score': 'Điểm Trầm cảm (PHQ-9)',
            'late_night_usage': 'Thói quen dùng mạng'
        },
        # Bình thường = Xanh dương, Thức khuya = Đỏ (Nguy hiểm)
        color_discrete_map={'Sinh hoạt bình thường': '#3498db', 'Thức khuya dùng MXH': '#e74c3c'}
    )
    
    # Bật lại legend vì giờ chúng ta cần chú thích màu sắc cho Thói quen thức khuya
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14), showlegend=True)
    return fig

# ==========================================
# TAB 2 & 3: MENTAL RISK & ARCHETYPE
# ==========================================
def plot_mental_risk_factors(df):
    df_plot = df.copy()
    df_plot['primary_platform'] = df_plot['primary_platform'].astype(str).str.title()
    risk_df = df_plot.groupby(['primary_platform', 'late_night_usage'])['mental_health_level'].mean().reset_index()
    risk_df['late_night_usage'] = safe_map_binary(risk_df['late_night_usage'], 'Sinh hoạt bình thường', 'Thức khuya dùng MXH')
    
    fig = px.bar(
        risk_df, x='primary_platform', y='mental_health_level', color='late_night_usage', barmode='group',
        labels={'mental_health_level': 'Mức độ Rủi ro Tâm lý', 'primary_platform': 'Nền tảng', 'late_night_usage': 'Thói quen'},
        color_discrete_sequence=['#2ecc71', '#e74c3c'] 
    )
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14))
    return fig

def plot_content_risk(df):
    df_plot = df.copy()
    df_plot['dominant_content_type'] = df_plot['dominant_content_type'].astype(str).str.title()
    risk_df = df_plot.groupby(['dominant_content_type', 'social_comparison_trigger'])['mental_health_level'].mean().reset_index()
    
    risk_df['social_comparison_trigger'] = safe_map_binary(risk_df['social_comparison_trigger'], 'Không so sánh bản thân', 'Có nảy sinh tự ti/so sánh')
    
    fig = px.bar(
        risk_df, 
        x='dominant_content_type', 
        y='mental_health_level', 
        color='social_comparison_trigger',
        barmode='group',
        labels={
            'mental_health_level': 'Mức độ Rủi ro Tâm lý', 
            'dominant_content_type': 'Loại nội dung tiêu thụ',
            'social_comparison_trigger': 'Bẫy tâm lý'
        },
        color_discrete_sequence=['#3498db', '#e74c3c'] 
    )
    
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14), xaxis={'categoryorder':'total descending'})
    return fig

def plot_archetype_activity_comparison(df):
    df_plot = df.copy()
    df_plot['user_archetype'] = df_plot['user_archetype'].astype(str).str.title()
    agg_df = df_plot.groupby(['user_archetype', 'social_comparison_trigger'])['mental_health_level'].mean().reset_index()
    
    agg_df['social_comparison_trigger'] = safe_map_binary(agg_df['social_comparison_trigger'], 'Không nảy sinh so sánh', 'Bị áp lực so sánh (Tự ti)')
    
    fig = px.bar(
        agg_df, x='user_archetype', y='mental_health_level', color='social_comparison_trigger', 
        barmode='group',
        labels={'mental_health_level': 'Rủi ro Tâm lý', 'user_archetype': 'Nhóm người dùng (Archetype)', 'social_comparison_trigger': 'Yếu tố kích hoạt'},
        # Màu Xám và Màu Tím theo đúng Insight 6
        color_discrete_sequence=['#bdc3c7', '#8e44ad'] 
    )
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14))
    return fig
def plot_platform_content_time(df):
    """Biểu đồ Hình 8: Phân tích 3 biến Nền tảng, Nội dung và Thời lượng sử dụng"""
    # Lọc bỏ giá trị rỗng của 3 biến này
    df_plot = df.dropna(subset=['primary_platform', 'dominant_content_type', 'daily_screen_time_hours']).copy()
    
    # Viết hoa chữ cái đầu cho đẹp
    df_plot['primary_platform'] = df_plot['primary_platform'].astype(str).str.title()
    df_plot['dominant_content_type'] = df_plot['dominant_content_type'].astype(str).str.title()

    # Tính trung bình số giờ sử dụng theo Nền tảng và Loại nội dung
    agg_df = df_plot.groupby(['primary_platform', 'dominant_content_type'])['daily_screen_time_hours'].mean().reset_index()

    fig = px.bar(
        agg_df,
        x='primary_platform',
        y='daily_screen_time_hours',
        color='dominant_content_type',
        barmode='group', # Xếp các cột cạnh nhau để so sánh
        labels={
            'primary_platform': 'Nền tảng mạng xã hội',
            'daily_screen_time_hours': 'Thời lượng sử dụng trung bình (Giờ/Ngày)',
            'dominant_content_type': 'Loại nội dung'
        }
    )
    # ACADEMIC_TEMPLATE đã có sẵn ở đầu file của bạn
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14))
    
    return fig

# ==========================================
# TAB 4: GAD-7 & PHQ-9 COMORBIDITY
# ==========================================
def plot_gad7_vs_phq9_marginal(df):
    df_plot = df.copy()
    df_plot['social_comparison_trigger'] = safe_map_binary(df_plot['social_comparison_trigger'], 'Bình thường', 'Bị kích hoạt tự ti')
    
    fig = px.scatter(
        df_plot, x='gad_7_score', y='phq_9_score', color='social_comparison_trigger',
        marginal_x="box", marginal_y="box", opacity=0.5,
        labels={'gad_7_score': 'Lo âu (GAD-7)', 'phq_9_score': 'Trầm cảm (PHQ-9)', 'social_comparison_trigger': 'Trạng thái tâm lý'},
        # Bình thường = Xám, Kích hoạt = Đỏ (Theo Insight 7)
        color_discrete_sequence=['#95a5a6', '#e74c3c'] 
    )
    fig.update_layout(template=ACADEMIC_TEMPLATE, font=dict(family="Arial", size=14))
    return fig

    