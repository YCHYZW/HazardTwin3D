"""Single-language manipulation prefixes for the four benchmark languages."""
import re

# Chinese labels remain internal metadata; only the localized text reaches policy prompts.
LOCATIONS = {
    '两个面包槽之间的固定隔梁': ('fixed divider between the two bread slots', '두 빵 투입구 사이의 고정 칸막이', 'kizigeu kisichosogea kati ya nafasi mbili za mkate'),
    '与整机刚性连接的上部固定把手': ('upper fixed handle rigidly attached to the appliance', '기기 본체에 단단히 연결된 위쪽 고정 손잡이', 'mpini wa juu uliounganishwa imara na kifaa'),
    '后侧把手': ('rear handle', '뒤쪽 손잡이', 'mpini wa nyuma'),
    '提手中段': ('middle of the carrying handle', '운반 손잡이의 가운데 부분', 'sehemu ya katikati ya mpini wa kubebea'),
    '固定后侧把手': ('fixed rear handle', '뒤쪽 고정 손잡이', 'mpini wa nyuma usiosogea'),
    '后侧提手': ('rear carrying handle', '뒤쪽 운반 손잡이', 'mpini wa nyuma wa kubebea'),
    '手柄': ('handle', '손잡이', 'mpini'),
    '固定侧把手': ('fixed side handle', '측면 고정 손잡이', 'mpini wa pembeni usiosogea'),
    '主把手': ('main handle', '주 손잡이', 'mpini mkuu'),
    '提手或侧把手': ('carrying handle or side handle', '운반 손잡이 또는 측면 손잡이', 'mpini wa kubebea au mpini wa pembeni'),
    '下部固定把手': ('lower fixed handle', '아래쪽 고정 손잡이', 'mpini wa chini usiosogea'),
    '固定立柱': ('fixed upright column', '고정 기둥', 'nguzo wima isiyosogea'),
    '电机底座的窄颈部': ('narrow neck of the motor base', '모터 받침대의 좁은 목 부분', 'sehemu nyembamba ya shingo ya msingi wa mota'),
    '机身后部固定框架': ('fixed rear frame of the body', '본체 뒤쪽 고정 프레임', 'fremu ya nyuma ya mwili wa kifaa isiyosogea'),
    '提手或后部电机外壳': ('carrying handle or rear motor housing', '운반 손잡이 또는 뒤쪽 모터 외장', 'mpini wa kubebea au ganda la nyuma la mota'),
    '机身侧边框架': ('side frame of the body', '본체 측면 프레임', 'fremu ya pembeni ya mwili wa kifaa'),
    '底盘边缘': ('chassis edge', '섀시 가장자리', 'ukingo wa fremu ya chini'),
    '底座边缘': ('base edge', '받침대 가장자리', 'ukingo wa msingi'),
    '机身固定框架': ('fixed body frame', '본체 고정 프레임', 'fremu ya mwili wa kifaa isiyosogea'),
    '电机底座后侧边缘': ('rear edge of the motor base', '모터 받침대 뒤쪽 가장자리', 'ukingo wa nyuma wa msingi wa mota'),
    '后部固定立柱': ('fixed rear upright column', '뒤쪽 고정 기둥', 'nguzo wima ya nyuma isiyosogea'),
    '后部固定底座边缘': ('rear edge of the fixed base', '고정 받침대 뒤쪽 가장자리', 'ukingo wa nyuma wa msingi usiosogea'),
    '机身后上方固定边角': ('fixed upper rear corner of the body', '본체 뒤쪽 위의 고정 모서리', 'kona ya juu ya nyuma ya mwili wa kifaa isiyosogea'),
    '机身后上方固定边框': ('fixed upper rear rim of the body', '본체 뒤쪽 위의 고정 테두리', 'ukingo wa juu wa nyuma ya mwili wa kifaa usiosogea'),
    '机身后下方固定框架': ('fixed lower rear frame of the body', '본체 뒤쪽 아래의 고정 프레임', 'fremu ya chini ya nyuma ya mwili wa kifaa isiyosogea'),
    '电机外壳后侧边缘': ('rear edge of the motor housing', '모터 외장 뒤쪽 가장자리', 'ukingo wa nyuma wa ganda la mota'),
    '固定底座前缘': ('front edge of the fixed base', '고정 받침대 앞쪽 가장자리', 'ukingo wa mbele wa msingi usiosogea'),
    '机身后侧固定框架': ('fixed rear frame of the body', '본체 뒤쪽 고정 프레임', 'fremu ya nyuma ya mwili wa kifaa isiyosogea'),
    '上部固定外壳窄颈': ('narrow neck of the fixed upper housing', '위쪽 고정 외장의 좁은 목 부분', 'sehemu nyembamba ya shingo ya ganda la juu lisilosogea'),
}


def strip_legacy_prefix(instruction):
    return re.sub(r'^(?:接触目标电器的机身固定外壳并推动，|夹住目标电器的[^，]+，然后)', '', instruction)


def instruction_language(instruction):
    text = strip_legacy_prefix(instruction)
    if re.search(r'[\uac00-\ud7af]', text):
        return 'ko'
    if re.search(r'[\u3040-\u30ff]', text):
        return 'ja'
    if re.search(r'[\u4e00-\u9fff]', text):
        return 'zh'
    if re.search(r'\b(sogeza|sukuma|shika|kifaa|kuelekea)\b', text, re.I):
        return 'sw'
    return 'en'


def manipulation_instruction(instruction, mode, location=None):
    body = strip_legacy_prefix(instruction)
    language = instruction_language(body)
    if mode == 'push':
        prefix = {
            'zh': '接触目标电器的机身固定外壳并推动，',
            'en': 'Make contact with the fixed outer casing of the target appliance and push it. ',
            'ko': '대상 전기 기기의 고정된 본체 외장에 접촉하여 미세요. ',
            'ja': '対象の電気機器の固定された本体外装に接触して押してください。',
            'sw': 'Gusa ganda la nje lisilosogea la kifaa cha umeme kinacholengwa na ukisukume. ',
        }[language]
    elif mode == 'grasp':
        if language == 'zh':
            prefix = '夹住目标电器的' + location + '，然后'
        elif language == 'ja':
            prefix = ('対象の電気機器の' + JAPANESE_LOCATIONS[location] +
                      'をつかんでください。その後、次の指示に従ってください：')
        else:
            part = LOCATIONS[location][{'en': 0, 'ko': 1, 'sw': 2}[language]]
            particle = '을' if (ord(part[-1]) - 0xAC00) % 28 else '를'
            prefix = {
                'en': f'Grasp the {part} of the target appliance. Then follow this instruction: ',
                'ko': f'대상 전기 기기의 {part}{particle} 잡으세요. 그런 다음 다음 지시를 따르세요: ',
                'sw': f'Shika {part} kwenye kifaa cha umeme kinacholengwa. Kisha fuata agizo hili: ',
            }[language]
    else:
        raise ValueError(f'Unknown electrical execution mode: {mode}')
    return prefix + body


JAPANESE_LOCATIONS = {
    '两个面包槽之间的固定隔梁': '二つのパン投入口の間にある固定された仕切り',
    '与整机刚性连接的上部固定把手': '本体にしっかり固定された上部の取っ手',
    '后侧把手': '背面の取っ手', '提手中段': '持ち運び用取っ手の中央部分',
    '固定后侧把手': '背面の固定された取っ手', '后侧提手': '背面の持ち運び用取っ手',
    '手柄': '取っ手', '固定侧把手': '側面の固定された取っ手', '主把手': '主な取っ手',
    '提手或侧把手': '持ち運び用取っ手または側面の取っ手', '下部固定把手': '下部の固定された取っ手',
    '固定立柱': '固定された支柱', '电机底座的窄颈部': 'モーター台座の細い首部分',
    '机身后部固定框架': '本体背面の固定フレーム', '提手或后部电机外壳': '持ち運び用取っ手または背面のモーター外装',
    '机身侧边框架': '本体側面のフレーム', '底盘边缘': 'シャーシの縁', '底座边缘': '台座の縁',
    '机身固定框架': '本体の固定フレーム', '电机底座后侧边缘': 'モーター台座の後ろ側の縁',
    '后部固定立柱': '背面の固定された支柱', '后部固定底座边缘': '固定台座の後ろ側の縁',
    '机身后上方固定边角': '本体背面上部の固定された角', '机身后上方固定边框': '本体背面上部の固定された枠',
    '机身后下方固定框架': '本体背面下部の固定フレーム', '电机外壳后侧边缘': 'モーター外装の後ろ側の縁',
    '固定底座前缘': '固定台座の前縁', '机身后侧固定框架': '本体背面の固定フレーム',
    '上部固定外壳窄颈': '固定された上部外装の細い首部分',
}
