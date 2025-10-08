#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Teste para forçar limpeza do cache do Streamlit
"""

import streamlit as st
import os

def test_cache_clear():
    """Força limpeza do cache do Streamlit"""
    
    print("🧹 LIMPANDO CACHE DO STREAMLIT")
    print("="*40)
    
    # Comandos para limpar cache
    commands = [
        "streamlit cache clear",
        "del temp_*.csv",  # Windows
        "rm temp_*.csv"    # Linux/Mac alternativo  
    ]
    
    for cmd in commands:
        try:
            print(f"📝 Executando: {cmd}")
            if "streamlit" in cmd:
                os.system(cmd)
            elif "del" in cmd and os.name == 'nt':  # Windows
                os.system(cmd)
            elif "rm" in cmd and os.name != 'nt':   # Linux/Mac
                os.system(cmd)
        except Exception as e:
            print(f"❌ Erro: {e}")
    
    print("\n✅ Limpeza concluída!")
    print("💡 Agora reinicie o Streamlit:")
    print("   python -m streamlit run app.py")

if __name__ == "__main__":
    test_cache_clear()