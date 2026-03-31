import numpy as np
from fisica import FisicaQuantica
from eletrostatica import Eletrostatica
from transporte import Transporte
from termica import Termica
from graficos import Plotagem
import sys

# Autor: Luiz Tiago Wilcke
# Parâmetros Globais
L_CH = 2.0e-9      # 2 nm
DIAMETRO = 3.0e-9  # 3 nm
EOT = 0.5e-9       # 0.5 nm
DX = 0.5e-10       # Passo da grade (0.5 Angstrom)
MATERIAL = "Si"    # Selecionável: "Si" ou "MoS2"
CONVERGENCIA = 1e-6
MAX_ITER = 100

def simular_nanotransistor():
    """
    Função principal para executar a modelagem autoconsistente.
    """
    print(f"--- Iniciando Modelagem de Nanotransistor de 2nm ---")
    print(f"Material: {MATERIAL} | Lch = {L_CH*1e9}nm | EOT = {EOT*1e9}nm")
    
    # Instanciar módulos
    m_ef = 0.19 if MATERIAL == "Si" else 0.45
    fisica = FisicaQuantica(L_canal=L_CH, m_efetiva=m_ef, dx=DX)
    eletro = Eletrostatica(L_canal=L_CH, diametro=DIAMETRO, EOT=EOT, dx=DX)
    transp = Transporte(temperatura=300)
    termic = Termica(L_canal=L_CH, diametro=DIAMETRO, dx=DX)
    plot = Plotagem()

    # Janela de energia para integração (eV)
    energias_fina = np.arange(-0.5, 1.2, 0.005) 
    energias_poisson = np.arange(-0.5, 1.2, 0.02) # Mais rápida para o loop Poisson
    
    Vgs_values = [0.0, 0.2, 0.4, 0.6, 0.7]
    Vds_values = np.linspace(0, 0.7, 8) # Reduzido para 8 para velocidade
    
    # Matrizes para armazenar resultados das curvas Id x Vds
    id_vds_family = np.zeros((len(Vgs_values), len(Vds_values)))
    
    # Loop de simulação
    for i, Vgs in enumerate(Vgs_values):
        print(f"Simulando familia Vgs = {Vgs}V...")
        for j, Vds in enumerate(Vds_values):
            phi_velho = np.zeros(fisica.N)
            n_eletrons = np.zeros(fisica.N)
            
            for k in range(20): # MAX_ITER reduzido para 20
                phi_novo = eletro.resolver_poisson_1d(n_eletrons, Vgs, 0.0, Vds)
                erro = np.max(np.abs(phi_novo - phi_velho))
                if erro < CONVERGENCIA:
                    break
                phi_velho = 0.5 * phi_novo + 0.5 * phi_velho
                
                H_inter = fisica.construir_hamiltoniano(phi_velho)
                Gr_lista_inter = []
                for E in energias_poisson:
                    Gr_val, _, _ = fisica.funcao_green_retardada(E, H_inter, 0.0, Vds)
                    Gr_lista_inter.append(Gr_val)
                n_eletrons = fisica.calcular_densidade_carga(energias_poisson, Gr_lista_inter, Vgs, Vds, 0.2) 
            
            # Cálculo final da corrente com grade fina
            H = fisica.construir_hamiltoniano(phi_novo)
            transmissoes = []
            for E in energias_fina:
                Gr, S_S, S_D = fisica.funcao_green_retardada(E, H, 0.0, Vds)
                T = fisica.calcular_transmitancia(E, Gr, S_S, S_D)
                transmissoes.append(T)
            
            Id = transp.calcular_corrente(energias_fina, np.array(transmissoes), Vgs, Vds, 0.2)
            id_vds_family[i, j] = Id

    # Geração de Relatório
    gerar_relatorio(Vgs_values, Vds_values, id_vds_family)
    
    # Plotagem
    plot.plotar_curvas_familias(Vds_values, id_vds_family, Vgs_values)
    
    # Plotagem Final (Exemplo para última condição)
    E_plot = energias_fina
    dos_final = []
    for E in E_plot:
         Gr, _, _ = fisica.funcao_green_retardada(E, H, 0.0, Vds) # Usar o Vds final do loop
         dos_final.append(fisica.densidade_de_estados(E, Gr))
    
    plot.plotar_dos_transmissao(E_plot, np.array(dos_final), np.array(transmissoes))
    
    # Efeito Térmico
    T_perfil = termic.resolver_equacao_calor(id_vds_family[-1, -1], 0.7)
    plot.heatmap_temperatura(fisica.x, T_perfil)
    
    print("Simulação concluída com sucesso!")

def gerar_relatorio(Vgs, Vds, Id_matriz):
    with open("resultados_2nm.txt", "w") as f:
        f.write("DADOS DE CARACTERIZAÇÃO - TRANSISTOR GAA 2NM\n")
        f.write("--------------------------------------------\n")
        f.write(f"Pesquisador Responsável: Luiz Tiago Wilcke\n")
        f.write(f"Configuração: Geometria Cilíndrica (Nanowire) | L_ch=2nm | Dr=3nm\n")
        f.write(f"Material do Canal: {MATERIAL} | Camada de Gate: HfO2 (EOT=0.5nm)\n\n")
        
        # Métricas de Desempenho Extraídas
        I_on = Id_matriz[-1, -1]
        I_off = Id_matriz[0, -1]
        gm_max = np.max(np.diff(Id_matriz[:, -1]) / np.diff(Vgs)) if len(Vgs) > 1 else 0
        
        f.write("PARÂMETROS EXTRAÍDOS:\n")
        f.write(f"Corrente de Estado Ligado (Ion): {I_on:.4e} A\n")
        f.write(f"Corrente de Vazamento (Ioff):   {I_off:.4e} A\n")
        f.write(f"Razão de Comutação Ion/Ioff:    {I_on/I_off:.2e}\n")
        f.write(f"Transcondutância Máxima (gm):   {gm_max:.4e} S\n\n")
        
        f.write("NOTA TÉCNICA: Os cálculos foram realizados via formalismo NEGF com inclusão da densidade de carga G< autoconsistente.\n")

if __name__ == "__main__":
    simular_nanotransistor()
