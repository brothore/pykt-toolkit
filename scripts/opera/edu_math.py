"""Post-hoc screen for plain integer equations only. No evaluation of generated code."""
import re
from fractions import Fraction
from edu_check import norm

def incorrect(text):
    s=norm(text).replace('−','-')
    if '=' not in s:return []
    bad=[]
    for part in re.split(r'[，；。、：,;:]',s):
        if not re.fullmatch(r'[0-9+×÷*/=\-]+',part):continue
        sides=part.split('=')
        if not all(re.fullmatch(r'\d{1,9}(?:[+×÷*/\-]\d{1,9}){0,8}',v) for v in sides):continue
        def calc(side):
            tokens=re.split(r'([+×÷*/\-])',side)
            terms=[Fraction(tokens[0])]
            for op,b in zip(tokens[1::2],tokens[2::2]):
                n=Fraction(b)
                if op=='+':terms.append(n)
                elif op=='-':terms.append(-n)
                elif op in '×*':terms[-1]*=n
                else:terms[-1]/=n
            return sum(terms)
        try:
            if len({calc(t) for t in sides})>1:bad.append(part)
        except ZeroDivisionError:bad.append(part)
    return bad
