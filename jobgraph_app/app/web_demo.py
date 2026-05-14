import json
import sys
from pathlib import Path

import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = BASE_DIR / "src"
OUTPUT_DIR = BASE_DIR / "outputs"

sys.path.append(str(SRC_DIR))

from enhanced_matcher import match_resume_job_enhanced
from enhanced_report_generator import generate_report
from batch_matcher import batch_match_resume_jobs

DEFAULT_RESUME = """姓名：沈玉科
国籍：中国
学历：本科
毕业院校：某某大学数学与统计学院
专业：数学与应用数学
求职方向：NLP算法实习生

技能：
Python、PyTorch、Transformers、BERT、LoRA、RAG、FastAPI、FAISS、Neo4j、命名实体识别、文本分类。

项目经历：
1. 基于 nanoGPT 的 LoRA 微调实验，实现参数高效微调。
2. 校园二手交易智能体项目，使用大模型工作流实现商品信息抽取、买卖双方匹配和邮件通知。
3. 学习过 NER、token classification、seqeval 评估、Transformers Trainer。
"""


DEFAULT_JOB = """岗位名称：NLP算法实习生

岗位要求：
1. 熟练掌握 NLP 基础理论和算法；
2. 熟悉文本分类、命名实体识别、语义匹配、问答系统；
3. 熟悉 PyTorch、Transformers 等深度学习框架；
4. 有 RAG、知识图谱、大模型微调经验者优先；
5. 能够独立开展研发工作，具备实验设计和问题分析能力。
"""


def show_list(title, items):
    st.subheader(title)

    if not items:
        st.write("暂无")
        return

    for item in items:
        st.write(f"- {item}")


def show_crf_entities(crf_entities):
    st.subheader("CRF 简历结构化抽取结果")

    if not crf_entities:
        st.write("暂无结构化实体")
        return

    label_name_map = {
        "NAME": "姓名",
        "CONT": "国籍",
        "EDU": "教育背景",
        "LOC": "地名",
        "ORG": "组织机构",
        "PRO": "专业",
        "RACE": "民族",
        "TITLE": "职称",
    }

    rows = []

    for entity_type, items in crf_entities.items():
        for item in items:
            rows.append({
                "实体": item.get("text", ""),
                "标签": entity_type,
                "含义": label_name_map.get(entity_type, entity_type),
                "位置": f"{item.get('start', '')}-{item.get('end', '')}",
            })

    st.dataframe(rows, use_container_width=True)


def main():
    st.set_page_config(
        page_title="JobGraph-RAG 简历岗位匹配系统",
        layout="wide"
    )

    st.title("JobGraph-RAG：中文简历岗位智能匹配系统")

    st.markdown(
        """
        本系统结合 **CRF 简历结构化实体抽取** 与 **技能规则匹配**，
        自动分析候选人与目标岗位之间的匹配情况，并生成岗位匹配分析报告。
        """
    )

    mode = st.radio(
        "请选择分析模式",
        ["单岗位匹配", "多岗位批量匹配"],
        horizontal=True
    )

    if mode == "单岗位匹配":
        col1, col2 = st.columns(2)

        with col1:
            resume_text = st.text_area(
                "请输入简历文本",
                value=DEFAULT_RESUME,
                height=450
            )

        with col2:
            job_text = st.text_area(
                "请输入岗位 JD",
                value=DEFAULT_JOB,
                height=450
            )

        if st.button("开始分析", type="primary"):
            if not resume_text.strip():
                st.error("请先输入简历文本")
                return

            if not job_text.strip():
                st.error("请先输入岗位 JD")
                return

            with st.spinner("正在分析，请稍候..."):
                result = match_resume_job_enhanced(resume_text, job_text)
                report = generate_report(result)

            st.success("分析完成！")

            st.header("一、匹配结果概览")

            m1, m2, m3, m4, m5 = st.columns(5)

            m1.metric("综合匹配分", result["final_score"])
            m2.metric("技能匹配分", result["skill_score"])
            m3.metric("语义相似度分", result["semantic_score"])
            m4.metric("结构信息分", result["structure_score"])
            m5.metric("匹配等级", result["match_level"])

            tab1, tab2, tab3, tab4 = st.tabs([
                "技能匹配",
                "简历结构化信息",
                "分析报告",
                "JSON 结果"
            ])

            with tab1:
                col_a, col_b, col_c = st.columns(3)

                with col_a:
                    show_list("已匹配技能", result.get("matched_skills", []))

                with col_b:
                    show_list("缺失技能", result.get("missing_skills", []))

                with col_c:
                    show_list("简历额外技能", result.get("extra_skills", []))

                show_list("识别到的项目经历", result.get("resume_projects", []))

                st.metric("项目经历分", result.get("project_score", 0))

            with tab2:
                show_crf_entities(result.get("crf_entities", {}))

                st.subheader("结构化字段汇总")
                st.write("学历：", "、".join(result.get("education", [])) or "暂无")
                st.write("学校 / 组织机构：", "、".join(result.get("organizations", [])) or "暂无")
                st.write("专业：", "、".join(result.get("majors", [])) or "暂无")
                st.write("职称：", "、".join(result.get("titles", [])) or "暂无")

            with tab3:
                st.markdown(report)

            with tab4:
                st.json(result)

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            result_path = OUTPUT_DIR / "web_match_result.json"
            report_path = OUTPUT_DIR / "web_match_report.md"

            with open(result_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)

            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report)

            st.info(f"JSON 结果已保存到：{result_path}")
            st.info(f"Markdown 报告已保存到：{report_path}")
    
    else:
        st.subheader("多岗位批量匹配")

        st.markdown(
            """
            该模式会读取 `data/raw/resume_01.txt` 作为简历输入，
            并批量匹配 `data/jobs/` 目录下的多个岗位 JD 文件。
            """
        )

        if st.button("开始多岗位批量匹配", type="primary"):
            with st.spinner("正在进行多岗位批量匹配，请稍候..."):
                all_results = batch_match_resume_jobs(resume_file="resume_01.txt")

            st.success("批量匹配完成！")

            rows = []

            for rank, item in enumerate(all_results, start=1):
                summary = item["summary"]

                rows.append({
                    "排名": rank,
                    "岗位名称": summary["job_name"],
                    "综合分": summary["final_score"],
                    "技能分": summary["skill_score"],
                    "语义分": summary["semantic_score"],
                    "结构分": summary["structure_score"],
                    "项目分": summary["project_score"],
                    "匹配等级": summary["match_level"],
                    "缺失技能": "、".join(summary["missing_skills"]) if summary["missing_skills"] else "暂无",
                })

            st.subheader("岗位匹配排行榜")
            st.dataframe(rows, use_container_width=True)

            best = all_results[0]["summary"]

            st.info(
                f"当前最推荐优先投递的岗位是："
                f"**{best['job_name']}**，综合匹配分为 **{best['final_score']}**，"
                f"匹配等级为 **{best['match_level']}**。"
            )

            st.subheader("岗位详细分析")

            for rank, item in enumerate(all_results, start=1):
                summary = item["summary"]

                with st.expander(f"Top {rank}：{summary['job_name']}"):
                    st.write(f"综合匹配分：{summary['final_score']}")
                    st.write(f"技能匹配分：{summary['skill_score']}")
                    st.write(f"语义相似度分：{summary['semantic_score']}")
                    st.write(f"结构信息分：{summary['structure_score']}")
                    st.write(f"项目经历分：{summary['project_score']}")
                    st.write(f"匹配等级：{summary['match_level']}")

                    st.write("已匹配技能：")
                    st.write("、".join(summary["matched_skills"]) if summary["matched_skills"] else "暂无")

                    st.write("缺失技能：")
                    st.write("、".join(summary["missing_skills"]) if summary["missing_skills"] else "暂无")


if __name__ == "__main__":
    main()