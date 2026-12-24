## 	定义数据结构和字段约束


"""跨电影对白的标注输入与单句语义标注。"""

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field


# 非空字符串
NonBlank = Annotated[str, Field(pattern=r"\S")]

# 对话行为
DialogueAct = Literal[
    "提问",
    "陈述",
    "回答",
    "解释",
    "评价",
    "调侃",
    "威胁",
    "反击",
    "请求",
    "拒绝",
    "其他",
    "不确定",
    "命令",
    "认同",
    "否认",
    "挑衅",
    "质疑",
]

# 问答话题
Topic = Literal[
    "身份",
    "找谁",
    "来意",
    "去向",
    "原因",
    "其他",
]

# 问句模式
QuestionMode = Literal[
    "真实询问",
    "确认",
    "反问",
    "设问",
    "非问句",
]

# 台词完整性
Completeness = Literal[
    "完整",
    "依赖上下文",
    "截断",
]

# 需要复核的原因
ReviewReason = Literal[
    "疑似转写错误",
    "语义不通",
    "严重歧义",
]


class DialogueInput(BaseModel):
    """提交给标注模型的目标台词及可选上下文。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    uid: NonBlank
    text: NonBlank
    prev: str | None = None
    next: str | None = None


class DialogueAnnotation(BaseModel):
    """标注模型返回的一条原始语义记录。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    uid: NonBlank
    acts: list[DialogueAct] = Field(min_length=1, max_length=3)
    question_mode: QuestionMode
    asks: list[Topic] = Field(max_length=2)
    answers: list[Topic] = Field(max_length=2)
    keywords: list[NonBlank] = Field(max_length=3)
    completeness: Completeness
    review_reasons: list[ReviewReason] = Field(max_length=3)
