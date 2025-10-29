import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer


st.set_page_config(
    page_title="企鹅分类器",
    page_icon=":penguin:",
    layout="wide"
)

DATA_PATH = "penguins-chinese.csv"
MODEL_PATH = "rfc_model.pkl"
MAP_PATH = "output_uniques.pkl"
FEATURE_PATH = "feature_names.pkl"

LOGO_PATH = "images/rigth_logo.png"
PENGUINS_SUMMARY_PATH = "images/penguins.png"
SPECIES_IMAGE_PATHS = {
    "阿德利企鹅": "images/阿德利企鹅.png",
    "巴布亚企鹅": "images/巴布亚企鹅.png",
    "帽带企鹅": "images/帽带企鹅.png"
}

def preprocess_data(df):
    """数据预处理：处理缺失值、编码分类特征"""
    correct_columns = ["企鹅的种类", "企鹅栖息的岛屿", "性别", "喙的深度", "翅膀的长度", "身体质量"]
    df_clean = df[correct_columns].copy()

    num_features = ["喙的深度", "翅膀的长度", "身体质量"]
    num_imputer = SimpleImputer(strategy="median")
    df_clean[num_features] = num_imputer.fit_transform(df_clean[num_features])

    cat_features = ["企鹅栖息的岛屿", "性别"]
    cat_imputer = SimpleImputer(strategy="most_frequent")
    df_clean[cat_features] = cat_imputer.fit_transform(df_clean[cat_features])

   
    encoder_island = OneHotEncoder(sparse_output=False, drop="first")
    island_encoded = encoder_island.fit_transform(df_clean[["企鹅栖息的岛屿"]])
    island_df = pd.DataFrame(
        island_encoded,
        columns=[f"岛屿_{cat}" for cat in encoder_island.categories_[0][1:]]  
    )

    encoder_sex = LabelEncoder()
    df_clean["性别_编码"] = encoder_sex.fit_transform(df_clean["性别"])

    label_encoder_species = LabelEncoder()
    df_clean["物种_编码"] = label_encoder_species.fit_transform(df_clean["企鹅的种类"])

    X = pd.concat([
        df_clean[num_features],
        island_df,
        df_clean[["性别_编码"]]
    ], axis=1)
    y = df_clean["物种_编码"]

    feature_names = num_features + list(island_df.columns) + ["性别_编码"]
    X.columns = feature_names

    return X, y, feature_names, label_encoder_species, encoder_island, encoder_sex

def train_and_save_model():
    """训练随机森林模型并保存（首次运行或模型文件缺失时调用）"""
    if not os.path.exists(DATA_PATH):
        st.error(f"数据集文件未找到！请确保{DATA_PATH}与代码在同一目录")
        st.stop()
    df = pd.read_csv(DATA_PATH, encoding='gbk')

    X, y, feature_names, label_encoder_species, _, _ = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rfc_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rfc_model.fit(X_train, y_train)

    train_acc = rfc_model.score(X_train, y_train)
    test_acc = rfc_model.score(X_test, y_test)
    st.success(f"模型训练完成！训练准确率：{train_acc:.2f}，测试准确率：{test_acc:.2f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rfc_model, f)
    
    with open(FEATURE_PATH, "wb") as f:
        pickle.dump(feature_names, f)
    
    species_map = dict(zip(
        label_encoder_species.transform(label_encoder_species.classes_),
        label_encoder_species.classes_
    ))
    output_uniques_map = {k: [v] for k, v in species_map.items()}
    with open(MAP_PATH, "wb") as f:
        pickle.dump(output_uniques_map, f)

    return rfc_model, output_uniques_map, feature_names

def load_model_or_train():
    """加载已保存的模型，若模型不存在则自动训练"""
    if os.path.exists(MODEL_PATH) and os.path.exists(MAP_PATH) and os.path.exists(FEATURE_PATH):
        with open(MODEL_PATH, "rb") as f:
            rfc_model = pickle.load(f)
        with open(MAP_PATH, "rb") as f:
            output_uniques_map = pickle.load(f)
        with open(FEATURE_PATH, "rb") as f:
            feature_names = pickle.load(f)
        return rfc_model, output_uniques_map, feature_names
    else:
        st.info("未检测到预训练模型，正在自动训练...")
        return train_and_save_model()

def process_user_input(island, sex, bill_depth, flipper_length, body_mass, feature_names):
    """将用户输入转换为模型可接受的特征格式（确保特征数量=6，与模型训练时一致）"""
    island_biscoe = 1 if island == "比斯科群岛" else 0
    island_dream = 1 if island == "德里姆岛" else 0

    sex_encoded = 1 if sex == "雄性" else 0

    input_data = [
        bill_depth,         
        flipper_length,      
        body_mass,           
        island_biscoe,       
        island_dream,        
        sex_encoded         
    ]
    input_df = pd.DataFrame([input_data], columns=feature_names)
    return input_df

def main():
    rfc_model, output_uniques_map, feature_names = load_model_or_train()
    with st.sidebar:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=100)
        else:
            st.write("🔍 请在images文件夹放入rigth_logo.png")
        
        st.title("请选择页面")
        page = st.selectbox(
            label="页面选择",
            options=["简介页面", "预测分类页面"],
            label_visibility="collapsed"
        )

    if page == "简介页面":
        st.title("企鹅分类器 :penguin:")

        st.header("一、数据集介绍")
        st.markdown("""
        帕尔默群岛企鹅数据集是数据科学入门的经典数据集，由Gorman等人收集并发布，包含**344条观测记录**，涵盖南极3种企鹅的核心生物学特征：
        - **阿德利企鹅**：体型较小，广泛分布于托尔森岛、比斯科群岛、德里姆岛
        - **巴布亚企鹅**：体型较大，主要栖息于比斯科群岛
        - **帽带企鹅**：颈部有黑色"帽带"纹路，仅栖息于德里姆岛
        
        数据集核心特征包括：企鹅栖息的岛屿、性别、喙的深度（毫米）、翅膀的长度（毫米）、身体质量（克），可用于物种分类、特征相关性分析等任务。
        """)

        st.header("二、三种企鹅对比图")
        if os.path.exists(PENGUINS_SUMMARY_PATH):
            st.image(PENGUINS_SUMMARY_PATH, caption="帕尔默群岛三种企鹅卡通图")
        else:
            st.warning("⚠️ 未找到三种企鹅汇总图（images/penguins.png），请补充图片文件")

    elif page == "预测分类页面":
        st.header("预测企鹅分类")
        st.markdown("""
        基于随机森林模型的企鹅物种预测工具！  
        请输入以下特征（数值参考实际范围：喙深度13-22mm，翅膀长度170-230mm，身体质量2700-6300g），点击"预测分类"获取结果。
        """)

        col_form, col_space, col_result = st.columns([3, 1, 2])

        with col_form:
            with st.form("user_input_form"):
                island = st.selectbox(
                    label="1. 企鹅栖息的岛屿",
                    options=["托尔森岛", "比斯科群岛", "德里姆岛"]
                )

                sex = st.selectbox(
                    label="2. 性别",
                    options=["雌性", "雄性"]
                )

                bill_depth = st.number_input(
                    label="3. 喙的深度（毫米）",
                    min_value=13.0,
                    max_value=22.0,
                    step=0.1,
                    value=18.0,
                    help="合理范围：13.0-22.0毫米"
                )

                flipper_length = st.number_input(
                    label="4. 翅膀的长度（毫米）",
                    min_value=170.0,
                    max_value=230.0,
                    step=1.0,
                    value=190.0,
                    help="合理范围：170.0-230.0毫米"
                )

                body_mass = st.number_input(
                    label="5. 身体质量（克）",
                    min_value=2700.0,
                    max_value=6300.0,
                    step=50.0,
                    value=3500.0,
                    help="合理范围：2700.0-6300.0克"
                )

                
                submitted = st.form_submit_button("预测分类", type="primary")

        
        with col_result:
            if not submitted:
                
                if os.path.exists(LOGO_PATH):
                    st.image(LOGO_PATH, width=300, caption="请输入特征并点击预测")
                else:
                    st.write("🔍 等待输入特征...")
            else:
                
                input_df = process_user_input(island, sex, bill_depth, flipper_length, body_mass, feature_names)
                
                predict_code = rfc_model.predict(input_df)[0]  
                predict_species = output_uniques_map[predict_code][0]  

                
                st.success("✅ 预测完成！")
                st.write(f"### 预测物种：**{predict_species}**")

                
                species_img_path = SPECIES_IMAGE_PATHS.get(predict_species)
                if os.path.exists(species_img_path):
                    st.image(species_img_path, width=300, caption=f"{predict_species}特征图")
                else:
                    st.warning(f"⚠️ 未找到{predict_species}图片，请补充{species_img_path}文件")

                
                species_knowledge = {
                    "阿德利企鹅": "📌 小知识：阿德利企鹅是南极最常见的企鹅，擅长在冰面快速行走，以磷虾和鱼类为食。",
                    "巴布亚企鹅": "📌 小知识：巴布亚企鹅又称'绅士企鹅'，游泳速度可达36公里/小时，是企鹅中游泳最快的物种之一。",
                    "帽带企鹅": "📌 小知识：帽带企鹅因颈部的黑色条纹形似帽带得名，性格较凶猛，常与其他企鹅争夺栖息地。"
                }
                st.markdown(species_knowledge.get(predict_species, ""))

if __name__ == "__main__":
    main()

