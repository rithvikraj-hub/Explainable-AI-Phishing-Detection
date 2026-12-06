import pandas as pd

df = pd.read_csv(
    "dataset/PhiUSIIL_Phishing_URL_Dataset.csv"
)

features = [
    "URL", "URLLength", "IsDomainIP", "TLDLength",
    "NoOfSubDomain", "HasObfuscation",
    "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "IsHTTPS"
]

print(df[features].sample(10, random_state=42).to_string(index=False))