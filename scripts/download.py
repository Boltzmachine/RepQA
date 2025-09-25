import requests
from bs4 import BeautifulSoup
import time
import json

# List of Harvard Health dictionary sections (A-Z)
sections = [
    "a-through-c", "d-through-i", "j-through-p", "q-through-z"
]

BASE_URL = "https://www.health.harvard.edu/"

def get_medical_terms(url):
    """Scrape medical terms from a Harvard Health dictionary page."""
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    
    if response.status_code != 200:
        print(f"Failed to retrieve: {url}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    terms = []
    
    # Extract terms (modify selector if needed)
    for term in soup.find_all("strong"):  # Terms are often in <strong> tags
        text = term.get_text(strip=True)
        if text and len(text) > 2:  # Ensure it's a valid term
            terms.append(text.lower().replace(":", ""))

    return list(set(terms))  # Remove duplicates

def scrape_all_terms():
    """Scrape all medical terms across Harvard Health sections."""
    all_terms = set()

    for section in sections:
        url = f"{BASE_URL}{section}"
        print(f"Scraping: {url}")
        
        terms = get_medical_terms(url)
        all_terms.update(terms)

        time.sleep(2)  # Pause to prevent server overload

    return sorted(all_terms)

# Run the scraper
medical_terms = scrape_all_terms()

# Save as JSON
with open("harvard_medical_terms.json", "w") as f:
    json.dump(medical_terms, f, indent=4)

print(f"✅ Scraped {len(medical_terms)} unique medical terms.")