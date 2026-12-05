import sqlite3
from datetime import datetime

DB_PATH = "interacoes_mpox.db"

def inicializar_banco():
    """Cria a tabela de auditoria de predições caso ainda não exista."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interacoes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_hora TEXT NOT NULL,
            nome_arquivo TEXT NOT NULL,
            tom_estimado TEXT NOT NULL,
            ita_valor REAL NOT NULL,
            classe_predita TEXT NOT NULL,
            confianca REAL NOT NULL,
            prob_acne REAL NOT NULL,
            prob_chickenpox REAL NOT NULL,
            prob_monkeypox REAL NOT NULL,
            prob_normal REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def registrar_interacao(nome_arquivo, tom_estimado, ita_valor, classe_predita, confianca, probs):
    """Insere uma nova classificação realizada pelo usuário no SQLite."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    agora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO interacoes (
            data_hora, nome_arquivo, tom_estimado, ita_valor,
            classe_predita, confianca, prob_acne, prob_chickenpox,
            prob_monkeypox, prob_normal
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        agora,
        nome_arquivo,
        tom_estimado,
        float(ita_valor),
        classe_predita,
        float(confianca),
        float(probs[0]),
        float(probs[1]),
        float(probs[2]),
        float(probs[3]),
    ))
    conn.commit()
    conn.close()

def listar_interacoes(limite=50):
    """Retorna os registros mais recentes salvos no banco de dados."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, data_hora, nome_arquivo, tom_estimado, ita_valor,
               classe_predita, confianca, prob_monkeypox
        FROM interacoes
        ORDER BY id DESC
        LIMIT ?
    """, (limite,))
    linhas = cursor.fetchall()
    conn.close()
    return linhas
