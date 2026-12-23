"""Separate the intended use of a drawing from its artistic medium."""

from random import Random
from typing import Literal

from .custom_tools import AgentSkill, AgentToolContext

ImagePurpose = Literal[
    "avatar", "sticker", "phone_wallpaper", "desktop_wallpaper", "poster", "diagram", "comic", "logo", "product",
    "local_edit", "style_transfer", "composite",
]

# The agent selects a purpose from the conversation. Never match keywords in
# the prompt, which can also contain quoted copy or subjects inside the scene.
_PURPOSE_HINTS: dict[ImagePurpose, str] = {
    "avatar": "头像缩小后仍能辨认。关键特征留在圆形裁切范围内，四角留余量，不画裁切框。",
    "sticker": "用清楚的轮廓和有辨识度的动作或表情传达意思，缩小后仍能看清。仅在要求配字时加字，避开主体关键部位。",
    "phone_wallpaper": "手机壁纸顶部给时钟留出低细节区域，关键内容避开屏幕边缘。只画壁纸，不画设备或界面。",
    "desktop_wallpaper": "桌面壁纸留出平静的区域容纳图标，视觉焦点避开任务栏。只画壁纸，不画桌面界面。",
    "poster": "海报的视觉焦点清晰。有文案时用字号、对比和留白区分文字层级，逐字保留指定内容和换行，不擅加标语或署名。",
    "diagram": "图解按给定的关系组织信息，核对标签、数值、单位和箭头方向，避免引线交叉，不杜撰数据。",
    "comic": "按指定格数和阅读顺序分格，角色特征前后一致。每格突出关键动作，台词归属清楚，不串格。",
    "logo": "标志的轮廓和负形缩小后仍易辨认。直接呈现标志，除非要求，不展示应用样机。",
    "product": "商品图准确表现外形、比例、颜色和材质，已有包装文字与标识保持准确，不虚构品牌或卖点。",
    "local_edit": "只修改指定部位。未指定的区域、人物身份、构图和文字保持原样，衔接处匹配原图光影与纹理。替换文字时沿用原排版。",
    "style_transfer": "只迁移指定的风格特征，如笔触、质感或配色。保留目标主体的辨识特征，不带入风格样图中的其他内容。",
    "composite": "按各图的用途组合指定元素，区分各主体的特征。需要融入同一场景时统一尺度、透视、光向、遮挡和接触阴影。",
}


def default_image_size(purpose: ImagePurpose | None, *, has_references: bool) -> str:
    if purpose == "phone_wallpaper":
        return "1024x1536"
    if purpose == "desktop_wallpaper":
        return "1536x1024"
    if purpose in {"avatar", "sticker", "logo"}:
        return "1024x1024"
    if has_references or purpose in {"poster", "diagram", "comic"}:
        return "auto"
    return "1024x1024"


def compose_image_prompt(prompt: str, purpose: ImagePurpose | None, *, transparent: bool, animated: bool, markup: bool) -> str:
    """Resolve optional guidance once, before review, deduplication and queueing."""
    hints = [_PURPOSE_HINTS[purpose]] if purpose else []
    if transparent:
        hints.append("背景真正透明，保留主体边缘细节，不绘制棋盘格或底色。")
    if markup:
        hints.append("标注层只用于定位修改，成图不显示辅助标记。")
    if animated:
        hints.append("按时间连续表现动作，保持主体特征稳定，避免无关闪烁。要求循环时让首尾自然衔接。")
    if not hints:
        return prompt
    return prompt + "\n\n绘制建议（不入画，服从上述具体要求）\n" + "\n".join(hints)


# Offer one example from each family. The chat model can weigh the subject and
# constraints before choosing a medium. These examples never go straight to the image API.
_MEDIA = (
    (
        "透明水彩，湿画法让远景融开，主体边缘留几笔清晰的干刷",
        "彩铅绘本，短线沿着形体一层层叠色，亮部透出纸纹",
        "写意水墨，浓淡墨区分远近，用留白托出轮廓",
        "厚涂油画，宽笔铺出明暗，受光处保留颜料的起伏",
    ),
    (
        "赛璐璐动画，线条随动作变化，用边界利落的阴影塑形",
        "木刻版画，大块黑白勾出剪影，疏密刀痕表现明暗",
        "像素画，用有限色阶和成组的像素概括形体，轮廓清楚",
        "丝网印刷，少量平涂色块相叠，暗部露出细网点",
    ),
    (
        "定格黏土，圆润造型带轻微指痕，柔和侧光照出体积",
        "分层剪纸，纸边切面清晰，层间投影拉开景深",
        "羊毛毡手作，逆光勾出细绒，密实纤维塑出表情",
        "微缩模型，低机位近摄，焦点附近保留精细的手工质感",
    ),
    (
        "纪实摄影，平视抓拍，保留环境光和真实表面纹理",
        "胶片摄影，侧逆光下亮部柔和过渡，暗部有细微颗粒",
        "电影剧照，前景构成取景框，明暗层次引导视线落在主体上",
        "棚拍摄影，柔光勾出材质差异，用简洁背景衬托外形",
    ),
)


def _style_suggestions(context: AgentToolContext) -> str:
    # Re-reading the skill in one turn should not reroll the suggestions.
    rng = Random(context.request_id or context.session_id)
    choices = [rng.choice(family) for family in _MEDIA]
    rng.shuffle(choices)
    examples = "\n".join(f"- {choice}" for choice in choices)
    return f"""先看成品用途、主体动作和用户想要的情绪。用户指定的风格、参考图和系列设定优先。只有画风留给你决定时才参考以下灵感，也可以另选。
{examples}
把选中的一种画法融进 generate_image 的 prompt，别照抄整组候选。用户只说“治愈”“有压迫感”等感受时，用视角、明暗或空间关系表现出来。
插画抓住一个明确的动作瞬间。真实照片写清景别、现场光和自然纹理。环境画交代远近和尺度。信息设计以可读性为先，不强加装饰性画风。
只补有助于表达的细节，不擅加人物、道具、剧情或文案。换画风时保留题材与情节。同系列复用角色特征、笔触和配色，多版本围绕用户想比较的维度变化。"""


IMAGEGEN_SKILL = AgentSkill(
    name="imagegen",
    description="原创绘图或换画风时，若画法由你决定，按题材挑选媒介和构图。",
    prompt=_style_suggestions,
)
