#!/usr/bin/env python3
"""
Test script az Ollama modell token/sec sebességének mérésére.

Futtatás:
    python test_tokens_per_sec.py
"""

from local_rag import init_vectorstore, ask

def main():
    """Inicializálja a RAG rendszert és teszt kérdéseket tesz fel."""
    print("=" * 70)
    print("  Token/sec mérés – BME TVSZ RAG Pipeline")
    print("=" * 70)

    # Inicializálja a vektoradatbázist
    collection = init_vectorstore()

    # Teszt kérdések
    test_queries = [
        "Mi a Tanulmányi és vizsgaszabályzat hivatalos rövidítése a dokumentum szerint?",
        "Milyen határidőig vonható vissza az őszi félévre tett aktív bejelentkezés?",
        "Maximum hány hallgató juthat egy oktatóra a laboratóriumi gyakorlatokon?",
    ]

    print("\n" + "=" * 70)
    print("  TESZT KÉRDÉSEK")
    print("=" * 70)

    for i, query in enumerate(test_queries, 1):
        print(f"\n[{i}/{len(test_queries)}] Kérdés: {query}")
        print("-" * 70)
        
        answer, hits = ask(collection, query=query, verbose=True)

    print("\n" + "=" * 70)
    print("  TESZT BEFEJEZVE")
    print("=" * 70)


if __name__ == "__main__":
    main()

