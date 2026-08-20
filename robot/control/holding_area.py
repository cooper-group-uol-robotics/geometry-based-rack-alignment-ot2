"""
Trolley (holding area) joint position registry.

Physical layout
---------------
The holding area is a 4-column × 3-row grid that stores racks
between experiment runs.

    Columns : A, B, C, D
    Rows    : 1, 2, 3

    Row 3 has stacked racks, so it has more depth levels:
      pos 3 → row 3, depth: mid_top    (shallow rack sitting on top of tall)
      pos 4 → row 3, depth: mid_bottom (tall rack sitting on top of shallow)
      pos 5 → row 3, depth: bottom     (deepest, straight down)

Position number → row + depth summary
--------------------------------------
  pos 1  →  row 1,  depth: bottom
  pos 2  →  row 2,  depth: bottom
  pos 3  →  row 3,  depth: mid_top
  pos 4  →  row 3,  depth: mid_bottom
  pos 5  →  row 3,  depth: bottom

Usage
-----
    from control.holding_area import (
        get_approach_sequence,
        get_depart_sequence,
        holding_area_top,
        describe_holding_pos,
    )

    # Move to hover above holding area position a1
    panda.move_to_joint_position(holding_area_top("a1"), speed_factor=0.05)

    # Get full descend sequence for a holding position
    for q in get_approach_sequence("b3"):
        panda.move_to_joint_position(q, speed_factor=0.05)
"""

# Depth level per position number
POSITION_DEPTH = {
    1: "bottom",
    2: "bottom",
    3: "mid_top",
    4: "mid_bottom",
    5: "bottom",
}

# Position number → which row dict to use
_ROW_MAP = {1: "row1", 2: "row2", 3: "row3", 4: "row3", 5: "row3"}

# Column A
_A = {
    "row1": {
        "top":    [1.5566375300507795,  0.6370433625840304,  0.3355036882834007,
                   -1.4351447284577523, -0.24305465679477486, 2.0601707284185617,  1.1587180370547705],
        "bottom": [1.6201826654848603,  0.7554171068087072,  0.24233249978079843,
                   -1.4894353510036304, -0.2310123604527429,  2.2475231367611843,  1.1587258698998224],
    },
    "row2": {
        "top":    [1.5854374478880846,  0.3298172197425574,  0.2860393757794883,
                   -1.910561001409564,  -0.13652543117602667, 2.250620990728583,   1.1587144444212956],
        "bottom": [1.773695237235019, 0.47724900549873134, 0.0835038802563386, 
                   -1.9474256171454292, -0.09985047479470571, 2.4448928691204284, 1.1451758617618102],
    },
    "row3": {
        "top":        [1.5466337692375887,  0.09628124749412804, 0.3681594093423874,
                       -2.2364013660832454, -0.08085320689744702, 2.3439524221950108,  1.2203000985044572],
        "mid_top":    [1.4467875255366713,  0.18487003175835862, 0.45512847653263705,
                       -2.3012011655840956, -0.16182053034070962, 2.488305364807276,   1.2392402436791194],
        "mid_bottom": [1.5150432922177572, 0.24529844428769318, 0.38044222499030617,
                        -2.3061288280486485, -0.17684958467880885, 2.5551248025186752, 1.2413700177727474],
        "bottom":     [1.567834559800332, 0.27114589371179276, 0.325404793604534, 
                       -2.3077812776613893, -0.1767758384346965, 2.5818232265393917, 1.2409766922849745],
    },

    "row1_2": {
        "top":    [1.5314149322593427, 0.40600106352253956, 0.3473789232864714,
                    -1.6249552733271242, -0.13043459206819807, 2.032186858400781, -0.4503216351612306],
        "bottom": [1.6007353557248034, 0.5069700208881444, 0.2573504312206978,
                    -1.725772488163234, -0.13238009164730735, 2.2403239425553214, -0.4503171592495508],
    },
}

# Column B
_B = {
    "row1": {
        "top":    [1.517642290114558,   0.5462763359672144,  0.11319725428419966,
                   -1.5570753922141194, -0.08030806433445913, 2.1303959422375827,  0.8689760091362728],
        "bottom": [1.543678359195823,   0.6769896801312765,  0.07799162402515122,
                   -1.6063922067106295, -0.0797342155451243,  2.312563093556298,   0.868963115459515],
    },
    "row2": {
        "top":    [1.4833003613578353,  0.25458959117790225, 0.13788332353842583,
                   -2.0033145747937655, -0.06186141898224785, 2.2832789373927644,  0.8689451013464066],
        "bottom":[1.6122896293757254, 0.41196678895699346, 0.004488386711857909, 
                  -2.0546843769623315, -0.03457737401127723, 2.5011280362341135, 0.8673746167081926],
    },
    "row3": {
        "top":        [1.7278267190079992,  -0.03763960593886543, -0.08419115381528308,
                       -2.406444906335128,  -0.03432490286758384,  2.4163663244777256,  0.901396394814882],
        "mid_top":    [1.3496465991421749,   0.09862292239643713,  0.27157424845596884,
                       -2.4068837611928173, -0.060036763002475096, 2.5324552733020993,  0.8837924232826758],
        "mid_bottom": [1.434840429347858, 0.16486923526253616, 0.18237854975755816,
                        -2.407510784080715, -0.05670398680564059, 2.5961983252039436, 0.8778037908143468],
        "bottom":     [1.5029759116562624, 0.19572296550399315, 0.11479103934677362,
                        -2.4085563643913317, -0.04546337993147929, 2.6279144971105786, 0.8691083005773127],
    },
    "row1_2": {
        "top":   [1.083229214994525, 0.37968985646151393, 0.5978541230403183,
                   -1.725965555492056, -0.2106664771835009, 2.058538991663191, -0.6158680388869511],
        "bottom": [1.2055091663009685, 0.47626672143349025, 0.4452762266137781,
                    -1.8185001985809357, -0.22352388419518737, 2.2634920931392246, -0.6073308004480514],
    },
}

# Column C
_C = {
    "row1": {
        "top":    [1.4204487988572372,  0.5799036979675293,  -0.03238528670466324,
                   -1.5024081564932752,  0.019061693369484004, 2.110760060999128,   0.6004592651584081],
        "bottom": [1.4151027511044552, 0.6912071879704793, -0.024376130295165797,
                    -1.5811956703299381, 0.01695340799788634, 2.304855852258536, 0.6080022138812475],
    },
    "row2": {
        "top":    [1.3022492170055564,  0.28505614483565617,  0.06827947294575948,
                   -1.9585113825392146, -0.025413136407733267, 2.2703573561244292,  0.6004570272026789],
        "bottom":  [1.326367306425013, 0.4420537067047438, 0.041254810151300926,
                     -2.0149019026957213, -0.029101945033934196, 2.4936257823838126, 0.6106285913435503],
    },
    "row3": {
        "top":        [1.5459951772773972,   0.030260096313507484, -0.21981106333329353,
                       -2.3117871193148116,  -0.0019845292825872696, 2.3584128798906194,  0.5440327400424414],
        "mid_top":    [1.5506188310419262,   0.13416554890291818,  -0.221229850718892,
                       -2.3543523718918484,   0.04875216816862424,  2.5181649795520205,  0.5086837341843407],
        "mid_bottom": [1.5223850199799787, 0.19978422031067963, -0.1910514532536791,
                        -2.365187151900008, 0.06750472107487375, 2.5937576246771474, 0.5029003225225541],
        "bottom":     [1.4950623518668658,   0.22773981119457043,  -0.1624305146019361,
                       -2.3642432670258637,   0.07093367508123417,  2.618002400451236,   0.4930556621184298],
    },

    "row1_2": {
        "top":   [1.0602050287365927, 0.3825862221134623, 0.3651408057510956,
                   -1.667808150620075, -0.1186408250530561, 2.040268654876285, -0.9057861174682214],
        "bottom":[1.1337919302739594, 0.4839345230763418, 0.26969937346981504,
                   -1.7641175143589687, -0.12041602339523935, 2.2452441867722404, -0.9057849940754196],
    },
}

# Column D
_D = {
    "row1": {
        "top": [1.5441295890446087, 0.7633459965799524, -0.4965294499536474,
                 -1.2839018449281392, 0.35276937037706374, 1.9873772542211743, 0.28047539403477934] ,
        "bottom":  [1.4792331330395103, 0.8620018037207577, -0.3812528799080774,
                     -1.3396880933527362, 0.3344347794167952, 2.1665027094417146, 0.28783683907982927],
    },
    "row2": {
        "top":    [1.5340059738577458,  0.45056473653980467, -0.43880324610357857,
                   -1.7640826558549705,  0.23438183427604348,  2.193793126795027,   0.21818611825091966],
        "bottom": [1.4841052361287568, 0.5752296600843729, -0.3640289239242961,
                    -1.831324147994058, 0.2706038509814915, 2.3859312487178377, 0.22903791757197348],
    },
    "row3": {
        "top":        [1.2933154563913378,  0.16840406883429893, -0.2219565287296451,
                       -2.1337783529717145,  0.05926445015930715, 2.328016845438207,   0.24954163337333637],
        "mid_top":   [1.3735209276699276, 0.26946002379010237, -0.29412342012556525,
                       -2.168371290307296, 0.10489955951770144, 2.453770483387841, 0.25766052514820553],
        "mid_bottom":  [1.3122234198259937, 0.32275590342387817, -0.22951673455335939,
                         -2.1733467688640524, 0.1055112193028132, 2.5172832064199633, 0.25766296738344957],
        "bottom":    [1.288676203735639, 0.34753388168519006, -0.20398194588300453,
                       -2.1788756682412664, 0.10587459203352842, 2.5450720644467193, 0.2576252300181968],
    },
    "row1_2": {
        "top":[0.7629986250232997, 0.5547388386306604, 0.527128595887569,
                -1.4524824041623121, -0.25221492788006195, 1.9453310553762648, -1.043601335229975],
        "bottom": [0.8301186051669087, 0.6367011587900084, 0.4195282041697373, 
                   -1.5580404000074637, -0.25217327319397187, 2.1443788958125642, -1.04360202367521],
    },
 
}


_COLUMN_MAP = {"a": _A, "b": _B, "c": _C, "d": _D}

# Core resolver

def _resolve(holding_pos: str) -> tuple:
    """
    Parse a holding area position ID (e.g. "a3") and return
    (row_dict, action_depth_key).
    """
    holding_pos = holding_pos.lower().strip()
    if len(holding_pos) != 2:
        raise ValueError(f"Holding position must be 2 characters e.g. 'a3'. Got: '{holding_pos}'")

    col = holding_pos[0]
    pos = int(holding_pos[1])

    if col not in _COLUMN_MAP:
        raise ValueError(f"Unknown column '{col}'. Valid: a, b, c, d.")
    if pos not in POSITION_DEPTH:
        raise ValueError(f"Unknown position number '{pos}'. Valid: 1–5.")

    row_dict     = _COLUMN_MAP[col][_ROW_MAP[pos]]
    action_depth = POSITION_DEPTH[pos]
    return row_dict, action_depth

# Public API

def holding_area_top(holding_pos: str) -> list:
    """
    Return the top (hover) joint position for a holding area position.
    Useful for using row3 tops as intermediate stepping waypoints.
    """
    row, _ = _resolve(holding_pos)
    return row["top"]


def get_approach_sequence(holding_pos: str) -> list:
    """
    Return [top, action_depth] — the two waypoints to descend into
    a holding area position.
    Call gripper action AFTER the last waypoint, then get_depart_sequence().
    """
    row, depth = _resolve(holding_pos)
    return [row["top"], row[depth]]


def get_depart_sequence(holding_pos: str) -> list:
    """
    Return [action_depth, top] — the two waypoints to ascend back out
    of a holding area position.
    Call this AFTER the gripper action.
    """
    row, depth = _resolve(holding_pos)
    return [row[depth], row["top"]]


def describe_holding_pos(holding_pos: str) -> str:
    """Human-readable description of a holding area position."""
    holding_pos = holding_pos.lower().strip()
    col         = holding_pos[0].upper()
    pos         = int(holding_pos[1])
    row_label   = _ROW_MAP[pos]
    depth       = POSITION_DEPTH[pos]
    return (f"Holding area {holding_pos.upper()}: "
            f"column {col}, {row_label}, position {pos} → depth '{depth}'")


# row1_2: the taller 300 ul tip rack, which spans rows 1 and 2

def get_row1_2_approach(col: str) -> list:
    """
    Return [top, bottom] joint positions for row1_2 of the given column.
    Used for both pick and dispose — robot travels Q_TRANSIT_2 → top → bottom.
    """
    row = _COLUMN_MAP[col.lower()]["row1_2"]
    return [row["top"], row["bottom"]]


def get_row1_2_depart(col: str) -> list:
    """
    Return [bottom, top] joint positions for row1_2 of the given column.
    Used after the gripper action — robot travels bottom → top → Q_TRANSIT_2.
    """
    row = _COLUMN_MAP[col.lower()]["row1_2"]
    return [row["bottom"], row["top"]]


def holding_area_row1_2_top(col: str) -> list:
    """Return the top (hover) joint position for row1_2 of the given column."""
    return _COLUMN_MAP[col.lower()]["row1_2"]["top"]