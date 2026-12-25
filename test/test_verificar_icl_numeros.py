# test/test_verificar_icl_numeros.py
# ─── Normalização de números por extenso na comparação do ASR ─────────────────
#
# `tools/verificar_icl_banco.py` compara a transcrição automática com o texto
# pedido (WER/CER). O ASR escreve números em dígitos ("26 dias e 738 milhas")
# e os livros usam números por extenso ("vinte e seis dias e setecentas e
# trinta e oito milhas"). Sem normalização, o WER marcava esses casos como
# erro (corrida 10 da matilde: WER 0.381 com o texto certo).
#
# Estes testes fixam `_palavras`/`_numeros_para_digitos`:
#   - números por extenso passam a dígitos ("vinte e seis" = "26");
#   - "um"/"uma" só contam como número dentro de uma expressão ("cento e um",
#     "um mil"); fora disso ficam como artigo ("um homem");
#   - "cem e um" = 101 (forma correta "cento e um" já dava 101);
#   - "mil milhões" = mil * 1 000 000 ("dois mil milhões" = 2000000000);
#   - a frase real das "vinte e seis"/"setecentas e trinta e oito milhas".

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "verificar_icl_banco.py"

_spec = importlib.util.spec_from_file_location("verificar_icl_banco", SCRIPT)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


class TestNumerosPorExtenso(unittest.TestCase):
    def verificar(self, casos):
        for texto, esperado in casos:
            with self.subTest(texto=texto):
                self.assertEqual(mod._palavras(texto), esperado)

    def test_casos_documentados(self):
        self.verificar([
            ("vinte e seis", ["26"]),
            ("setecentas e trinta e oito", ["738"]),
            ("setecentos e trinta e oito", ["738"]),
            ("dois mil e vinte e seis", ["2026"]),
            ("mil novecentos e oitenta e quatro", ["1984"]),
            ("trinta e oito mil", ["38000"]),
            ("um milhão e duzentos mil", ["1200000"]),
            ("um mil", ["1000"]),
            ("mil", ["1000"]),
            ("milhão", ["1000000"]),
            ("milhões", ["1000000"]),
            ("mil e um", ["1001"]),
            ("mil e uma", ["1001"]),
            ("cento e um", ["101"]),
            ("vinte e um", ["21"]),
            ("trinta e um mil e duzentos", ["31200"]),
            ("cem mil e um", ["100001"]),
        ])

    def test_variantes_de_grafia(self):
        # O texto normaliza para minúsculas mas não tira acentos.
        self.verificar([
            ("tres mil", ["3000"]),
            ("três mil", ["3000"]),
            ("dezasseis", ["16"]),
            ("dezesseis", ["16"]),
            ("catorze", ["14"]),
            ("quatorze", ["14"]),
            ("dezanove", ["19"]),
            ("dezenove", ["19"]),
            ("duzentas", ["200"]),
            ("seiscentas e duas", ["602"]),
        ])

    def test_cem_seguido_de_e(self):
        self.verificar([
            ("cem e um", ["101"]),
            ("cem e uma", ["101"]),
            ("cem e dois", ["102"]),
            ("cem e duas", ["102"]),
            ("cem e trinta", ["130"]),
            ("cem e trinta e oito", ["138"]),
            ("cem e um mil", ["101000"]),
        ])

    def test_milhoes(self):
        self.verificar([
            ("mil milhões", ["1000000000"]),
            ("um mil milhões", ["1000000000"]),
            ("dois mil milhões", ["2000000000"]),
            ("mil e quinhentos milhões", ["1500000000"]),
            ("dois mil e quinhentos milhões", ["2500000000"]),
            ("um milhão e um", ["1000001"]),
            ("um milhão e uma", ["1000001"]),
            ("milhão e um", ["1000001"]),
            ("dois milhões e um", ["2000001"]),
            ("um milhão e dois", ["1000002"]),
            ("um milhão e duzentos", ["1000200"]),
            ("mil milhões e um", ["1000000001"]),
            ("milhão e mil", ["1001000"]),
            ("um milhão e um mil", ["1001000"]),
        ])

    def test_um_como_artigo_fica_palavra(self):
        self.verificar([
            ("um homem", ["um", "homem"]),
            ("uma mulher", ["uma", "mulher"]),
            ("um homem e uma mulher", ["um", "homem", "e", "uma", "mulher"]),
            ("dois e três", ["2", "e", "3"]),
            ("mil e uma noites", ["1001", "noites"]),
        ])

    def test_frase_das_26_milhas(self):
        extenso = (
            "E foi aí, depois de vinte e seis dias e setecentas e trinta e "
            "oito milhas, que acabou a sua viagem."
        )
        digitos = (
            "E foi aí, depois de 26 dias e 738 milhas, que acabou a sua viagem."
        )
        esperado = ["e", "foi", "aí", "depois", "de", "26", "dias", "e", "738",
                    "milhas", "que", "acabou", "a", "sua", "viagem"]
        self.assertEqual(mod._palavras(extenso), esperado)
        self.assertEqual(mod._palavras(extenso), mod._palavras(digitos))

    def test_pontuacao_e_maiusculas(self):
        self.assertEqual(mod._palavras("Vinte e seis, SETECENTAS e trinta e oito!"),
                         ["26", "738"])
        self.assertEqual(mod._palavras(""), [])
        self.assertEqual(mod._palavras(None), [])


if __name__ == "__main__":
    unittest.main()
