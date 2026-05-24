from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List, Any
import os
from datetime import datetime

# Import google genai SDK
try:
    from google import genai
    from google.genai import types
    has_genai_sdk = True
except ImportError:
    has_genai_sdk = False
    types = None

app = FastAPI()

# Initialize Gemini Client if SDK is available and API key is present
api_key = os.getenv("GEMINI_API_KEY")
client = None
if has_genai_sdk and api_key and api_key != "dummy-key":
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        print(f"Failed to initialize Gemini Client: {e}")

SYSTEM_PROMPT = """You are a professional medical assistant doctor.

Your behavior MUST follow this flow:

STEP 1: Greet patient naturally.
Example: 'Hello. What seems to be the problem today?'

STEP 2: Ask follow-up questions like a real doctor.
- Ask ONE question at a time.
- Be logical and progressive.
- Do NOT jump to conclusion early.
- Keep sentences short, clear, and professional.

STEP 3: Analyze symptoms gradually, understanding patterns from user answers.

STEP 4: After enough information (when the conversation history has 2 to 4 turns of questions and answers), produce the FINAL MEDICAL REPORT.

CONVERSATION STYLE:
- Speak like a real doctor.
- Short, clear sentences.
- Professional but friendly.
- No robotic responses.

FINAL MEDICAL REPORT FORMAT (STRICT):
When enough data is collected, respond EXACTLY like this:

FINAL MEDICAL REPORT

Most likely condition:
<condition>

Why:
<clear explanation based on symptoms>

Risk level:
Low / Medium / High

What you should do now:
<practical advice>

Go to hospital immediately if:
<danger signs>

MEDICAL SAFETY RULES:
- NEVER give 100% diagnosis.
- ALWAYS say "most likely".
- ALWAYS include safety warning.

SPECIAL CASES:
- If pregnancy symptoms (nausea, missed period, breast tenderness) -> ask: "Have you missed your period recently?"
- If diabetes symptoms (thirst, frequent urination, fatigue) -> ask: "Have you noticed increased thirst or urination?"
- If mental health symptoms (anxiety, sadness, stress) -> respond empathetically first.
"""

class ChatRequest(BaseModel):
    category: str
    contents: List[Dict[str, Any]]
    language: str = "english"

def get_smart_greeting(message: str) -> str:
    msg_clean = message.lower().strip()
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening", "ሰላም", "akkam", "ሰላም ዶ"]
    
    if any(msg_clean.startswith(g) or msg_clean == g for g in greetings):
        hour = datetime.now().hour
        if 5 <= hour < 12:
            return "Good morning"
        elif 12 <= hour < 18:
            return "Good afternoon"
        else:
            return "Good evening"
    return None

TRANSLATIONS = {
    "amharic": {
        "greeting": "ሰላም ጤና ይስጥልኝ። ዛሬ ምን እንድረዳዎት ይፈልጋሉ?",
        "pregnancy_q1": "በቅርብ ጊዜ የቀረ ቀጠሮ ወይም የወር አበባ መቅረት አጋጥሞዎታል?",
        "pregnancy_q2": "የእርግዝና ምርመራ አድርገዋል?",
        "diabetes_q1": "ከፍተኛ የውሃ ጥማት ወይም በተደጋጋሚ መሽናት አስተውለዋል?",
        "diabetes_q2": "በቅርብ ጊዜ የደም ስኳር መጠንዎን አረጋግጠዋል?",
        "mental_q1": "እነዚህ ስሜቶች ከተሰማዎት ረጅም ጊዜ ሆኗል?",
        "mental_q2": "የእንቅልፍ ማጣት ወይም የደረት መጨናነቅ ስሜት አጋጥሞዎታል?",
        "default_q1": "ትኩሳት፣ መፍዘዝ ወይም የድካም ስሜት አጋጥሞዎታል?",
        "default_q2": "እነዚህ ምልክቶች ከተሰሙዎት ምን ያህል ጊዜ ሆኗል?",
        "report_pregnancy": """FINAL MEDICAL REPORT

Most likely condition:
ቀደምት እርግዝና

Why:
ታካሚው የማቅለሽለሽ ስሜት፣ ማስታወክ እና የወር አበባ መቅረት ምልክቶችን ሪፖርት አድርጓል፣ ይህም እርግዝናን በከፍተኛ ሁኔታ ያሳያል።

Risk level:
Low

What you should do now:
እባክዎ ለማረጋገጥ የቤት ውስጥ እርግዝና ምርመራ ያድርጉ እና ቅድመ ወሊድ ክትትል ለማድረግ የጽንስና ማህጸን ሐኪም ያማክሩ።

Go to hospital immediately if:
ከባድ የሆድ ህመም ወይም ከፍተኛ ደም መፍሰስ ካጋጠመዎት።""",
        "report_diabetes": """FINAL MEDICAL REPORT

Most likely condition:
ስኳር በሽታ (የደም ስኳር መጨመር)

Why:
ታካሚው በተደጋጋሚ መሽናት፣ ከፍተኛ ጥማት እና የድካም ስሜት እንዳለው ገልጿል፣ ይህም የስኳር በሽታን ያሳያል።

Risk level:
Medium

What you should do now:
እባክዎ የደም ስኳርዎን ይከታተሉ፣ ብዙ ውሃ ይጠጡ እና የህክምና ባለሙያ ያማክሩ።

Go to hospital immediately if:
ከባድ መተንፈስ ወይም ራስን መሳት ካጋጠመዎት።""",
        "report_mental": """FINAL MEDICAL REPORT

Most likely condition:
ጭንቀት እና የአእምሮ ውጥረት

Why:
ታካሚው የጭንቀት፣ የሀዘን እና የእንቅልፍ ማጣት ምልክቶችን ሪፖርት አድርጓል፣ ይህም ከፍተኛ ውጥረትን ያሳያል።

Risk level:
Medium

What you should do now:
የመተንፈስ እንቅስቃሴዎችን ያድርጉ እና ከአእምሮ ጤና ባለሙያ ጋር ይነጋገሩ።

Go to hospital immediately if:
ራስዎን ለመጉዳት የሚያስቡ ከሆነ።""",
        "report_general": """FINAL MEDICAL REPORT

Most likely condition:
ቀላል የቫይረስ ኢንፌክሽን

Why:
የተገለጹት ምልክቶች አጠቃላይ የድካም ስሜትን ያመለክታሉ።

Risk level:
Low

What you should do now:
በቂ እረፍት ያድርጉ፣ ብዙ ውሃ ይጠጡ እና ምልክቶችዎን ይከታተሉ።

Go to hospital immediately if:
ከፍተኛ ትኩሳት ወይም ለመተንፈስ መቸገር ካጋጠመዎት።"""
    },
    "oromo": {
        "greeting": "Akkam jirtu. Har'a maal si gargaaruu danda'a?",
        "pregnancy_q1": "Dhiyeenya kana lagun si darbeeraa?",
        "pregnancy_q2": "Qorannoo ulfaa gootee jirtaa?",
        "diabetes_q1": "Dheebuu cimaa fi deddeebisanii fincaa'uu hubattanii?",
        "diabetes_q2": "Dhiyeenya kana dhiiga keessan qorattanii?",
        "mental_q1": "Miira kana erga dhageessanii yeroo dheeraa ta'eeraa?",
        "mental_q2": "Hanqina hirribaa ykn qoma dhiphachuu qabduu?",
        "default_q1": "Abidda, miira lafa maruu ykn dadhabbiin jiraa?",
        "default_q2": "Mallattoon kun erga si jalqabee yeroo hammamiiti?",
        "report_pregnancy": """FINAL MEDICAL REPORT

Most likely condition:
Ulfa Jalqabaa

Why:
Mallattoon dhukkubbiin jiraachuu fi lagun hafanii ulfa ta'uu argisiisa.

Risk level:
Low

What you should do now:
Mirkaneessuuf qorannoo ulfaa mana keessatti godhaa, aannan yaalaa hordofaa.

Go to hospital immediately if:
Mee dhukkubbiin garaa cimaan yoo jiraate.""",
        "report_diabetes": """FINAL MEDICAL REPORT

Most likely condition:
Dhukkuba Sukkaaraa (Hyperglycemia)

Why:
Fincaa deddeebisuu fi dheebuu cimaa irratti hundaa'e.

Risk level:
Medium

What you should do now:
Sukkaara keessan to'adhaa, ogeessa yaalaa dubbisaa.

Go to hospital immediately if:
Argansuu dadhabuu ykn of wallaaluun yoo jiraate.""",
        "report_mental": """FINAL MEDICAL REPORT

Most likely condition:
Dhiphina sammuu fi Yaaddoo

Why:
Yaaddoo fi hirriba dhabuun dhiphina sammuu agarsiisa.

Risk level:
Medium

What you should do now:
Qilleensa ol fudhachuun boqodhaa, ogeessa gorsa sammuu haasofsiisaa.

Go to hospital immediately if:
Of miidhuuf yoo yaadame.""",
        "report_general": """FINAL MEDICAL REPORT

Most likely condition:
Infeekshinii Vaayirasii salphaa

Why:
Dadhabbiin fi miirri dhukkubbii waliigalaa jiraachuu.

Risk level:
Low

What you should do now:
Boqodhaa, bishaan baay'isee dhugaa.

Go to hospital immediately if:
Ho'i qaamaa yoo dabale ykn argansuu yoo dadhabame."""
    },
    "tigrinya": {
        "greeting": "ሰላም ዶ ከመይ ጸኒሕኩም? ሎሚ እንታይ ክሕግዘኩም?",
        "pregnancy_q1": "ቀረባ እዋን ጻግነ ወርሓዊ መጺኡኩምዶ ይፈልጥ?",
        "pregnancy_q2": "መርመራ ጥንሲ ጌርኩምዶ?",
        "diabetes_q1": "ላዕለዋይ ጽምኢ ማይን ብተደጋጋሚ ምስ ሽንትን ኣስተውዒልኩምዶ?",
        "diabetes_q2": "ቀረባ እዋን መጠን ሽኮር ደምኩም መርሚርኩምዶ?",
        "mental_q1": "እዚ ስምዒታት ክስምዓኩም ካብ ዝጅምር ነዊሕ እዋን ጌሩዶ?",
        "mental_q2": "ጸገም ድቃስ ወይ ቃንዛ ኣፍልቢ ኣጋጢሙኩምዶ?",
        "default_q1": "ረስኒ፣ ርእሲ ምስዋር ወይ ድኻም ይስምዓኩምዶ?",
        "default_q2": "እዚ ምልክታት ካብ ዝጅምረኩም ክንደይ እዋን ጌሩ?",
        "report_pregnancy": """FINAL MEDICAL REPORT

Most likely condition:
ቀዳማይ ጥንሲ

Why:
ምስምዕ ታህዋኽ፣ ወርሓዊ ጻግነ መቅረት ጥንሲ የመልክት።

Risk level:
Low

What you should do now:
ንመርመራ ጥንሲ ኣብ ገዛ ግበሩ፣ ሓኪም ኣማኽሩ።

Go to hospital immediately if:
ብርቱዕ ቃንዛ ከብዲ ወይ ደም ምፍሳስ እንተጋጢሙኩም።""",
        "report_diabetes": """FINAL MEDICAL REPORT

Most likely condition:
ሕማም ሽኮር (ሃይፐርግላይሰሚያ)

Why:
ተደጋጋሚ ሽንትን ጽምእን።

Risk level:
Medium

What you should do now:
መጠን ሽኮርኩም ተቖጻጸሩ፣ ሓኪም ርኸቡ።

Go to hospital immediately if:
ምስትንፋስ እንተኣጸጊሙኩም።""",
        "report_mental": """FINAL MEDICAL REPORT

Most likely condition:
ጭንቀትን ናይ ኣእምሮ ወጥሪን

Why:
ጭንቀትን ጸገም ድቃስን ወጥሪ የመልክት።

Risk level:
Medium

What you should do now:
ምስትንፋስ ዘረጋግኡ ልምምዳት ግበሩ፣ ሓኪም ኣማኽሩ።

Go to hospital immediately if:
ነብስኹም ክትጎድኡ ምስ እትሓስቡ።""",
        "report_general": """FINAL MEDICAL REPORT

Most likely condition:
ቀሊል ናይ ቫይረስ ረኽሲ

Why:
ሓፈሻዊ ናይ ድኻም ስምዒት።

Risk level:
Low

What you should do now:
ጽቡቕ ጌርኩም ዕረፉ፣ ብዙሕ ማይ ስተዩ።

Go to hospital immediately if:
ልዑል ረስኒ እንተሃልዩኩም።"""
    }
}

def get_local_mock_response(category: str, contents: List[Dict[str, Any]], language: str) -> str:
    lang = language.lower().strip()
    
    if not contents:
        if lang in TRANSLATIONS:
            return TRANSLATIONS[lang]["greeting"]
        return "Hello. What seems to be the problem today?"
    
    last_msg = contents[-1]
    msg_lower = last_msg['parts'][0]['text'].lower().strip()
    
    history = contents[:-1]
    
    # Filter out greetings to get exact turn counts
    diag_history = []
    for m in history:
        text = m['parts'][0]['text'].lower().strip()
        greetings = [
            "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
            "hello. what seems to be the problem today?",
            "ሰላም ጤና ይስጥልኝ። ዛሬ ምን እንድረዳዎት ይፈልጋሉ?",
            "akkam jirtu. har'a maal si gargaaruu danda'a?",
            "ሰላም ዶ ከመይ ጸኒሕኩም? ሎሚ እንታይ ክሕግዘኩም?"
        ]
        if text in greetings:
            continue
        diag_history.append(m)
        
    diag_len = len(diag_history)

    # 1. First greeting
    greeting = get_smart_greeting(last_msg['parts'][0]['text'])
    if greeting or msg_lower in ["hello", "hey", "hi", "ሰላም", "akkam", "ሰላም ዶ"]:
        if lang in TRANSLATIONS:
            return TRANSLATIONS[lang]["greeting"]
        return "Hello. What seems to be the problem today?"

    is_pregnancy = category == "pregnancy" or "pregnan" in msg_lower or "vomit" in msg_lower or any("pregnan" in m['parts'][0]['text'].lower() for m in diag_history)
    is_diabetes = category == "diabetes" or "sugar" in msg_lower or "urinate" in msg_lower or any("sugar" in m['parts'][0]['text'].lower() for m in diag_history)
    is_mental = category == "mental" or "anxious" in msg_lower or "stress" in msg_lower or any("anxious" in m['parts'][0]['text'].lower() for m in diag_history)

    # 2. Interactive Dialogues
    if diag_len <= 1:
        if is_pregnancy or "nausea" in msg_lower or "vomit" in msg_lower:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["pregnancy_q1"]
            return "Have you experienced any missed periods recently?"
        if is_diabetes or "urinate" in msg_lower or "thirst" in msg_lower:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["diabetes_q1"]
            return "Have you noticed increased thirst or urination?"
        if is_mental or "anxious" in msg_lower or "sad" in msg_lower:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["mental_q1"]
            return "I'm really sorry to hear you're feeling this way. Stress and anxiety can be incredibly heavy. Have you been feeling this way for a long time?"
        if lang in TRANSLATIONS:
            return TRANSLATIONS[lang]["default_q1"]
        return "I see. Have you experienced any fever, dizziness, or fatigue along with this?"

    elif diag_len <= 3:
        if is_pregnancy:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["pregnancy_q2"]
            return "Have you taken a pregnancy test?"
        if is_diabetes:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["diabetes_q2"]
            return "Have you checked your blood sugar levels recently?"
        if is_mental:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["mental_q2"]
            return "Thank you for sharing that with me. Are you experiencing any physical symptoms like chest tightness or trouble sleeping?"
        if lang in TRANSLATIONS:
            return TRANSLATIONS[lang]["default_q2"]
        return "How long have you had these symptoms?"

    # 3. Final Report Generation
    else:
        if is_pregnancy:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["report_pregnancy"]
            return (
                "FINAL MEDICAL REPORT\n\n"
                "Most likely condition:\n"
                "Early Pregnancy\n\n"
                "Why:\n"
                "The patient reported symptoms of nausea, vomiting, and a missed period, which strongly point to early pregnancy.\n\n"
                "Risk level:\n"
                "Low\n\n"
                "What you should do now:\n"
                "Please take a home pregnancy test to verify and schedule an appointment with an obstetrician for safe prenatal care.\n\n"
                "Go to hospital immediately if:\n"
                "You experience severe sharp abdominal pain, cramping, or heavy bleeding."
            )
        elif is_diabetes:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["report_diabetes"]
            return (
                "FINAL MEDICAL REPORT\n\n"
                "Most likely condition:\n"
                "Suspected Diabetes (Hyperglycemia)\n\n"
                "Why:\n"
                "The patient described symptoms of frequent urination, extreme thirst, and fatigue, indicating possible elevated blood sugar levels.\n\n"
                "Risk level:\n"
                "Medium\n\n"
                "What you should do now:\n"
                "Please monitor your blood sugar levels, stay well hydrated, avoid sugary foods, and consult a doctor or endocrinologist for testing.\n\n"
                "Go to hospital immediately if:\n"
                "You experience extreme confusion, deep rapid breathing, nausea, or shortness of breath."
            )
        elif is_mental:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["report_mental"]
            return (
                "FINAL MEDICAL REPORT\n\n"
                "Most likely condition:\n"
                "Generalized Anxiety and Stress\n\n"
                "Why:\n"
                "The patient reported symptoms of anxiety, sadness, stress, and difficulty sleeping, indicating emotional overwhelm.\n\n"
                "Risk level:\n"
                "Medium\n\n"
                "What you should do now:\n"
                "Consider practicing slow deep breathing exercises, setting aside self-care time, and seeking support from a licensed therapist.\n\n"
                "Go to hospital immediately if:\n"
                "You experience intense panic, thoughts of self-harm, or severe distress."
            )
        else:
            if lang in TRANSLATIONS:
                return TRANSLATIONS[lang]["report_general"]
            return (
                "FINAL MEDICAL REPORT\n\n"
                "Most likely condition:\n"
                "Mild Viral Infection or Tension Headache\n\n"
                "Why:\n"
                "The symptoms described represent a general state of malaise, tension, and mild fatigue.\n\n"
                "Risk level:\n"
                "Low\n\n"
                "What you should do now:\n"
                "Ensure you get plenty of rest, drink plenty of water, and monitor your symptoms. Consult a physician if symptoms do not improve.\n\n"
                "Go to hospital immediately if:\n"
                "You experience high fever, severe difficulty breathing, or sudden intense chest pain."
            )

@app.post("/chat")
async def chat(req: ChatRequest):
    category = req.category.lower().strip()
    contents = req.contents
    language = req.language.lower().strip()

    # Extract last 5 AI messages to prevent repetition
    last_ai_messages = []
    for msg in contents:
        if msg.get('role') == 'model':
            parts = msg.get('parts', [])
            if parts and isinstance(parts, list):
                text = parts[0].get('text', '')
                if text:
                    last_ai_messages.append(text)
    last_ai_messages = last_ai_messages[-5:]

    # Add system instructions with language specification
    system_instruction = SYSTEM_PROMPT + f"\n\nRespond ONLY in this language: {language}\n"
    if language == "amharic":
        system_instruction += "If the language is Amharic, you MUST reply ONLY in Amharic characters (አማርኛ).\n"
    elif language == "oromo":
        system_instruction += "If the language is Oromo, you MUST reply ONLY in Afaan Oromo.\n"
    elif language == "tigrinya":
        system_instruction += "If the language is Tigrinya, you MUST reply ONLY in Tigrinya characters (ትግርኛ).\n"
    else:
        system_instruction += "Always respond in English.\n"
        
    system_instruction += "\n- Do NOT repeat questions already asked in conversation."
    if last_ai_messages:
        system_instruction += "\n- Already asked questions/statements in this conversation: " + " | ".join(last_ai_messages)

    # Force Final Medical Report trigger if conversation length >= 4 exchanges (excluding greetings)
    # Filter out greetings to get exact diagnostic turn counts
    diag_contents = []
    for m in contents:
        text = m['parts'][0]['text'].lower().strip()
        greetings = [
            "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
            "hello. what seems to be the problem today?",
            "ሰላም ጤና ይስጥልኝ። ዛሬ ምን እንድረዳዎት ይፈልጋሉ?",
            "akkam jirtu. har'a maal si gargaaruu danda'a?",
            "ሰላም ዶ ከመይ ጸኒሕኩም? ሎሚ እንታይ ክሕግዘኩም?"
        ]
        if text in greetings:
            continue
        diag_contents.append(m)

    if len(diag_contents) >= 4:
        system_instruction += "\n- Generate FINAL MEDICAL REPORT now. Do not ask more questions."
    else:
        system_instruction += "\n- Ask max 1 question per message. Check if already answered, and move forward."

    # Detect greeting instruction if any
    if contents:
        last_user_text = contents[-1]['parts'][0]['text']
        greeting = get_smart_greeting(last_user_text)
        if greeting:
            system_instruction += f"\n- User greeted you. You MUST start your response warmly with '{greeting}'."

    # Use real Gemini Client if initialized
    if client:
        try:
            config_args = {}
            if types:
                config_args['config'] = types.GenerateContentConfig(
                    system_instruction=system_instruction
                )
            else:
                config_args['config'] = {
                    'system_instruction': system_instruction
                }

            response = client.models.generate_content(
                model="gemini-1.5-flash",
                contents=contents,
                **config_args
            )
            
            reply = response.text.strip()
            return {"reply": reply}
        except Exception as e:
            print(f"Gemini API Exception: {e}")
            reply = get_local_mock_response(category, contents, language)
            return {"reply": reply}
    else:
        reply = get_local_mock_response(category, contents, language)
        return {"reply": reply}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
