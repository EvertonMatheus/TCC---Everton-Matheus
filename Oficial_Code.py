import os
import re
import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_google_vertexai import ChatVertexAI
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv
from time import sleep

#  Carrega variáveis de ambiente (.env)
load_dotenv()

GENAI_PROJECT_ID = os.getenv("GENAI_PROJECT_ID")
GENAI_LOCATION = os.getenv("GENAI_LOCATION")

#  Função auxiliar para separar classificação e justificativa
def parse_analysis(analysis_text: str):
    # Garantia de tipo
    if not isinstance(analysis_text, str):
        return "Unknown", "Could not parse analysis"

    # Limpa o texto
    text = analysis_text.replace("**", "").strip()

    # Define separadores possíveis
    separators = [" — ", "–", "—", "-", ":"]

    classification = "Unknown"
    justification = ""

    # Tenta dividir o texto no primeiro separador encontrado
    for sep in separators:
        if sep in text:
            parts = text.split(sep, 1)
            classification = parts[0].strip()
            justification = parts[1].strip() if len(parts) > 1 else ""
            break

    # Caso não encontre separador, tenta detectar apenas palavras-chave conhecidas
    if classification == "Unknown":
        lowered = text.lower()
        if "relevant" in lowered:
            classification = "Relevant"
        elif "irrelevant" in lowered:
            classification = "Irrelevant"
        elif "cr report" in lowered or "defect" in lowered:
            classification = "CR report"
        justification = text

    return classification, justification


# --- Função de análise individual ---
def analyze_TC_EXPLANATION_gemini(row, llm):
    """Executa a análise de uma única linha usando o modelo Gemini."""
    template = """
        You are a senior software testing expert specializing in Android mobile testing. 
    Your goal is to analyze the field TC_EXPLANATION from a given test execution and determine if it provides any *relevant* information that could improve the test case documentation
    — specifically the “TC_ID_COMMENTS” or “Initial Setup” fields. but is necessary valide if the information is conflicting with the present TC_Steps ou TC_Expected_results.

    Each Test Case ID (TC_ID, e.g., “EXEC-12345”) may have multiple executions, and each execution contain a 'TC_EXPLANATION'.
    The TC_EXPLANATION often contains observations from testers, notes about device behavior, or feedback from previous runs.
    Your task is to classify each TC_EXPLANATION into one of the following categories:
    - Relevant → Provides useful or actionable information (e.g., suggests an improvement, correction, setup change, or additional note that enhances test coverage or clarity).  
    - Irrelevant → Adds no meaningful value to the test case (e.g., restates known information, mentions versions or minor details, or contains general comments or
      Contains information from a defect report (any mention of “IKSW” or similar CR identifiers).  
    - Exception: If “IKSW” is mentioned alongside a clear suggestion for change (e.g., “According to IKSW-123, the setup needs modification”), classify as Relevant if the information
     is not present on the filed of test.
     
     Additional rules:
    1. Ignore Chinese text: Everything after a sequence of “################” represents the same content in Chinese. Only analyze the English portion before it.  
    2. Mentions of “OTA” should be considered *irrelevant*.  
    3. Mentions of regional features (e.g., “Feature not supported in Europe”) should be treated as *relevant* if they imply the need to document regional differences in the test case. Be more creterious
    when validatin information about region limitation.  
    4. Mentions such as “tested by ODM”, “version 1.2.3”, or “verified build” are *irrelevant*.
    5. You will face some explanation containing limitation about devices, not about the test. Always you found any mention about any device
    in this list (Taipei,Lamulite, Manila, Paros, Cancun 5G+, Fogo 5G+, Aura, Glory, Wrangler, Vienna, Malmo, Manaus 5G NA, Velar,
     Boston NA, Cancun 5G+ , Cusco, Cusco +, Macan, Devon 5G, Paris, Utah, Nevada, Equator, Orlando, Mumbai, Naples, Urus, Porto, Noida, Fuji,
      Nice, Explorer , Prado NA, Bogota, Houston NA, Houston India, Orion,Milos, Milos +) e.g: glory not support.. don't consider as
      relevant, since is a device limitation, not a issue on the test case.  
    5. Justify your decision briefly and clearly after giving the classification.
    6. Follow a pattern in the analisys output following the classification and the justification, e.g: classification - Justification

   

    Test fields:
    Each analysis includes:
    - ID: {TC_ID}
    - TC_ID_SUMMARY: {TC_ID_SUMMARY}
    - Initial Setup: {TC_ID_INITIAL_SETUP}
    - TC_ID_STEPS: {TC_ID_STEPS}
    - Expected Results: {TC_ID_EXPECTED_RESULT}
    - TC_ID_COMMENTS: {TC_ID_COMMENTS}
    
    TC_EXPLANATION: "{TC_EXPLANATION}"
    
    Few-shot examples:

    Example 1:
    TC_EXPLANATION: "According to IKSW-12345, Bluetooth pairing process has changed; step 3 should include pressing 'OK' after timeout."
    Output: Relevant — The explanation provides actionable change instructions related to setup and steps. (IF THE INFORMATION IS NOT ON CURRENT FIELDS)
    
    Example 2:
    TC_EXPLANATION: "IKSW-56789: issue found when connecting to Wi-Fi."
    Output: CR report — The note refers to a defect report and does not describe any improvement.
    
    Example 3:
    TC_EXPLANATION: "Tested by ODM team using version 1.3.0, same result."
    Output: Irrelevant — The note only mentions version and origin of test.
    
    Example 4:
    TC_EXPLANATION: "Feature not supported in Europe region."
    Output: Relevant — Contains important regional limitation that should be documented.
    
    Example 5:
    TC_EXPLANATION: "FROM V1UIS35H.11-39-28-4 TO V2UI35.43-12 HW: NS, BUILD:CID50 CARRIER:RETBR or BOTA from"
    Output: Irrelevant — Information about device used for test, not relevant information
    
    Example 6:
    TC_EXPLANATION: "[CoreReg] Milos Plus ROW W - Adapt widget cannot open AQI details when AQI icon is tapped"
    Output: Irrelevant — Sometimes CR report will not be together with ID "IKSW", only a tag [tag] and the summary. For these cases consider irrelevant + cr report
       
     Example 7*
    TC_EXPLANATION: "SKU: XT2315-1 TMO sim card: 312-874-8782"
    Output: Irrelevant — only information about the device used for test, no relevant information 
    
    Example 8*
    TC_EXPLANATION: "Softbank"
    Output: Irrelevant — region information without a context should be consider as irrelevant since lack of context.  
    
    """

    prompt = PromptTemplate(
        input_variables=[
            "TC_ID", "TC_ID_SUMMARY", "TC_ID_INITIAL_SETUP",
            "TC_ID_STEPS", "TC_ID_EXPECTED_RESULT",
            "TC_ID_COMMENTS", "TC_EXPLANATION"
        ],
        template=template,
    )

    chain = RunnableSequence(first=prompt, last=llm)
    try:
        response = chain.invoke({
            "TC_ID": row["TC_ID"],
            "TC_ID_SUMMARY": row["TC_ID_SUMMARY"],
            "TC_ID_INITIAL_SETUP": row["TC_ID_INITIAL_SETUP"],
            "TC_ID_STEPS": row["TC_ID_STEPS"],
            "TC_ID_EXPECTED_RESULT": row["TC_ID_EXPECTED_RESULT"],
            "TC_ID_COMMENTS": row["TC_ID_COMMENTS"],
            "TC_EXPLANATION": row["TC_EXPLANATION"]
        })
    except Exception as exception:
        print(exception)
        return "Unknown", "Error during LLM response"

    # Recupera resposta do modelo
    analysis_text = getattr(response, "content", str(response))
    return parse_analysis(analysis_text)


# --- Função principal ---
def run_gemini_analysis(filepath: str):
    """Executa a análise de todas as TC_EXPLANATIONs e gera uma linha por TC_EXECUTION_ID."""
    df = pd.read_csv(filepath, encoding="latin1")
    df["TEST_DATE"] = pd.to_datetime(df["TEST_DATE"], format="%d-%b-%y", errors="coerce")
    df = df.sort_values(by=["TC_ID", "TEST_DATE"], ascending=[True, False])

    llm_gemini = ChatVertexAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        vertexai=True,
        project=GENAI_PROJECT_ID,
        location=GENAI_LOCATION,
    )

    results = []
    total_tests = len(df)
    total_conc = len(df)

    for i, row in df.iterrows():
        remaining = total_tests - (i + 1)
        print(f"🔹 Analisando teste {i + 1}/{total_tests} — ID: {row['TC_ID']} | EXEC: {row['TC_EXECUTION_ID']}")
        print(f"⏳ Restantes: {total_conc} | Concluídos: {total_tests - total_conc}")

        classification, justification = analyze_TC_EXPLANATION_gemini(row, llm_gemini)

        results.append({
            "TC_ID": row["TC_ID"],
            "TC_EXECUTION_ID": row["TC_EXECUTION_ID"],
            "TEST_DATE": row["TEST_DATE"],
            "TC_EXPLANATION": row["TC_EXPLANATION"],
            "Classification": classification,
            "Justification": justification,
            "Manual_validation": ""
        })

        print("✅ Análise concluída\n")
        sleep(2)
        total_conc -= 1
    output_df = pd.DataFrame(results)
    output_df.to_csv("results_FINAL_600_OFICIAL.csv", index=False, encoding="utf-8-sig")
    print("✅ Resultados salvos em 'results_FINAL_600_OFICIAL.csv' — uma linha por execução")


if __name__ == "__main__":
    run_gemini_analysis("oficial_Data/Third_base_600.csv")
