import base64
import datetime
import struct
import zlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# ------------------------------- #
# Page Config & Custom CSS Styling
# ------------------------------- #
st.set_page_config(
    page_title="Predicting Gold Price in Cambodia",
    page_icon="🪙",
    layout="wide",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

* {
    transition: all 0.25s ease-in-out;
}

.stApp {
    background: linear-gradient(120deg, #fdf0d5, #f5c9c6);
    font-family: 'Space Grotesk', sans-serif;
    color: #1a1a1a;
}

h1, h2, h3, h4, h5, h6 {
    color: #231942;
    font-weight: 600;
}

.hero-banner {
    background: linear-gradient(135deg, rgba(255, 248, 231, 0.9), rgba(255, 224, 178, 0.85));
    border: 1px solid #f4a261;
    border-radius: 20px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 24px rgba(233, 196, 106, 0.35);
    display: flex;
    align-items: center;
    gap: 1.25rem;
}

.hero-icon {
    font-size: 3.2rem;
    line-height: 1;
    animation: floatGold 3s ease-in-out infinite;
}

@keyframes floatGold {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-6px); }
}

.element-container:has(.stMetric) {
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid #f4a261;
    border-radius: 20px;
    padding: 1rem;
    box-shadow: 0 0 20px rgba(233, 196, 106, 0.35);
}

.stDataFrame {
    background-color: #fff;
    border-radius: 12px;
    padding: 0.5rem;
    box-shadow: 0 0 8px rgba(255, 183, 197, 0.3);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

button[kind="primary"] {
    background: linear-gradient(45deg, #f77f00, #fcbf49);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    box-shadow: 0 4px 14px rgba(244, 162, 97, 0.4);
    padding: 0.6rem 1.2rem;
}

button[kind="primary"]:hover {
    background: linear-gradient(45deg, #fcbf49, #f77f00);
    transform: scale(1.03);
}

.stAlert {
    border-radius: 12px;
    border: 1px solid #ffafcc;
    background: #fff0f6;
}

.js-plotly-plot .plot-container .svg-container {
    border-radius: 12px;
    box-shadow: 0 0 15px rgba(244, 162, 97, 0.2);
    background-color: #fef9f7 !important;
}

a {
    color: #ef476f;
    font-weight: 600;
    text-decoration: none;
}
a:hover {
    text-decoration: underline;
}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------- #
# Embedded Historical Data (2018-05-03 to 2025-06-13, KHR/gram)
# Losslessly delta-encoded & zlib+base85 compressed so no CSV file is needed.
# ------------------------------- #
_EMBEDDED_START_DATE = datetime.date(2018, 5, 3)
_EMBEDDED_GOLD_B85 = (
    "c-l>x2UJzp)5Q-KP{H0}C6+`{>|%*nFt*sS#1^qduqTSW5H&U=HbhZl!(fRb_Kr1THx?8Hdx^cFVguiNzneQ>-ru!Y;yd@8G"
    "qY#Uo|*eR^{kMo>ut=OjOO1z@#!LYvKf=|L1e|(#%%p4GKb&Wy%71+AyRp+NGg9vd={CN-<awTMXY_(+>GhPPs!ZIbgN~|l9"
    "wXm9QNAES0cUg7<16on5u6@QeKOAr`c;CIX{fGbs3Cl<YLT4&W*TbuXW|K8*fCO<uImLabr5o6Up_?UJK`J??)o;Jo}I{4rM"
    "oH$On7vyA+Wl$s+q%U-ekzO+I6$s(-EHMH<yM<{NzUW#3-*418?wJK|+b-}fS|4vJjNWK6?*B3oSSeXjVHjn6Cd?`Hpq)Gvq"
    "cdS*rLn$Gjx${17U1p5mZlcv6}2OpnY#%xX!IeA;;Kq372Y_C0hAmRaD=lF@ljuw1&@T0xfW}V0t{O`A1BoUjgRpU&(?^n*a"
    "3ieyUrP(o&fR4u8(ffw;TyUbuD^H%gA@bS7m}ED5-(BwL$Y-N+8q*T|uYzT~?ps#O7*BlggA0qEi}bxBGVGJRb{!t<z=l$Vj"
    "Y-6}=9j_riM=)s93wd6{B@DB{JsSYR%fv9o4i?MO?_~DDpHtduCl*@#&$PY_RVWdR(#(TN$kPtv{5{<;UO4Z!rpG!B*gPOvG"
    ")~&S3|JpP8MT6fz?am{!H;KjNP5@i*!FFlDUsD9l<<K&#VRqcM#_eS>Y*nEsEo8T|37a$@@ftzBQ(u#f#GL?l1dHf9!vX9VM"
    "}S2KevcjK^8+eO<6+4zZtI%9tQ9-TcPhvw+`o@N=nzF+YN#KloSp2F#VaKXOJaX9nVXIqW(Cc3oZVGYb>95I%1O#|%CUCk}7"
    "a_vYW>H|OQC@{}B#oZ0;Mrxiar*mDVPRP`Yju<MC(w+L93=AIbr>BM2b^7$`%<{9`=oxi(-fqSY*^S?zhYTU~a^YEg^WWnyg"
    "SUc3gm=2m_uH<7Bet%opn149`1U{WrF5M;$gW*8rHMnWTm;7s(Zm$I;kl)<-_@>BA?8#3abyZuUIkPlArefciT_P*NEhUfb!"
    ")eZ&NZcB;zusMuduK)N5ch$%9WtJn@8fqL>^_OUJoMvkxFJuB8J0n0N?Bt@7IZPycZ=*UV$31sXAb@z$@$)2854?D2zRHz?Q"
    "8ga6drfEAhL|lJFiCvvN^FHOy0i5)>G-WwtPSvvuCl_lEFV)Nn<LL^BdvV<(9_O<4kvKUrk&(!?WD6A{B{uqWW$9Sqmmju>C"
    "pq%mlM9Dw2m!?ez!5VG!p9!INRnM1HPdOqlwxihHMH!!JDR!#)FcwKVR(LyED)oAi+%PK#8z2=DdITiE_5dvbtVPPpj?)-yD"
    "Ie_+Q_Fs%c>rc^TK&G*Kf=eZxiqTEblGH`cqa<m=KcgEM^x-X6M)6w>VVDpw7{Ti<1Drwtd8L<IwX9d?0+lV`HxR%#mt2_t}"
    "kmt9ziX69W1M9+CAG{BVEQWX2!F3jACv8F7-r8$>(4Yqejqw<a&G4ZCc{@>aGcW$-J1TN+7&`DHdb(I-t74r7K7p5r89wwpE"
    "|LKEYiN8^vF|BodamZ4aO@;+=IOphzZ%nmWH~zl4Z$yO^6k3jL;1GE;fP2}J|A7jn1R@nTk~lBHj$_G&@1v`AGtJUjxj%j=l"
    "l?nwI|TbQN|pYi8h}UDFK%j=)ShT=nrQd1k1mgf!|@CxnQrghbL>v)wB4}9vo+$qsFT5<1M`=2Icu|>zBstBz}vP6Yb&lB>1"
    "y-n8*ll^rjw6S0C;~h&%!dU-BS{oVbULy_7E}iNksHaV8p=9>cld=gV3LI9-xDSrZ&{Qa>GVa2h^7Qcd>4#!zZiEc|T<&x*t"
    "IavIx}2SlQ&2V3FATWriso>tRZ<xZV`^P5Nrc~Cc$+5^@Fp4<EUu=kUdZ=9R2JZF+y3Fqv!MC`c?Ka=qH1KRlsjSkTG<%TcS"
    "u+M`$^5war`J6eu7|dhap$+6jJGdCJgWT7(IL-=yf76JEoDum5Hu37iYo47zZOBNzw1+np@!MN<J}+^|R@a#O#B@EmSekl$L"
    "9zZBo=oBS_EqSW$g>6QjVY!1@GZZ;1Cunk9tV%tgIzo2{8(z*`|~0WY)C;Dmb3qc;xZPSHgVVY`2PoaI~@PssGWVVJ&2e!q0"
    "U!xCr?=4n%%z74J}?BB(f0hU*+6}<WV-Yb3a^YwpS!8`4P!^#dv0-yXGzNPwa2Z_k6ysp)m``<E!qg)Py<&S0AEttH3NZ!6B"
    "nPv>r7g$Bv+%a5FZ7-h=$Ezr)^VY0@8qMZQG~mP9)w@R>sf*4BPvv`8?y6VV)8mWf<wjuuz4*L+L4m}6sH{>`<|{lJu5i=zg"
    "t9*U-{#P<>+p45fL)5u+TmS64kzJflJcR}RqCB&z;yUlxRtpfhI!>?d8G>ZDyrVTYKLHmNq@B+?z?=fanYj_9lKc(1fzU<#i"
    "{cXT!3ER=2n#Pn>UT1|XrHOmYEHGKkUU=SE`-VH@Vr4k}4O$XHE{!8*jkGTqa#iGOa9aY_NfYUD;OdGO_P%z+xFdLYa?Vro<"
    "t}*|t$AAsessr%p<uc!kbG={hUT!(jG<S&)SY_Kn>#ISLB}^K=TA}dF2nn><k|8&BHMpJ8x<F;9t><so)N3B;ckQfsg19jkw"
    "Z1$E|{K!<AI-@HEuIK%PM|eq60zrdJViTsMdvoNoM+q>2NoF19iHSF;BE-h^0^PK_i#WMl*VltJKtEdS*fJkAy$L@NFHjpBH"
    "4zeC?C{$eTsz>xAj#*U#iVjfP63nT+mup7|`durKtWF=eRfUug|*!I_OLd{;T-HXQ3q-;ktzxj$TfioYc}Gw&Sq_Ydyj^Fp1"
    "`DRiY4xc5X`4^Z>F;mZ<y7{_OM(V+t1`>7YY1fFL<IdNG<<G+;Jx`f=^Mb3X&+=*wL7e3KP{6pOSwC1fF&V7rBXP7^jpnrq7"
    "e<1a7fO4rAed~GhWdjboTD6$Kc2F*DN3S#X!6<4+FR<N8BXV4IVljPdH}WG7en$q-rx4#ZT08Ecaec_yDmCbbnPpOmWqqyv_"
    "u<?J{Ky0bkMp^hUDj-%`$9T7#FcxRqtQa$AH%b^HAcO_WjfF0p)V?jUety&yHx82lW$>di5YgksLDLk&*^&=Y;oO5j|SgbHG"
    "o_6gw1l=YyJa>3AwYaG4l<19!jl@*Zf<-+;J+H9D$=5hLGdzTdHgE*wW<><`8l(o;)3&$r*>#yY`&g4=s8@KF9x0jLP0dH_`"
    "bo2htZ3$L{kSvaqV=Ej7p;JbPO`9KU;#m<5{JYY)MsEqb#FP7j4sd&twlskV>S%ou>K-vH0%aBm5H@-t$TpZNNtwTbi#wc+l"
    "wx*~I_7uPhWbN6JnLL;htLCjYHH+3^XZ7oPFvv;E}p$R+#FCM|Sy~>F%C!yEmz$0p8>DAUO#_Xp1o}vE_;8T-Dwl2Tpxni0~"
    "o#<sFHc)TqE8K{qC$>(ZRu+I$FNr};{HcU)RU@`}s2#nu=8T35>FDPWa{dgs%wWH-_O#b$!1poCaP)2?2O9I6rxWY`)V>Vp&"
    ")?WtwF|xE9+7F#YBc!ybLKb1W(IX`6m?}1G4|5f4uY>O;MOOwUd_EzsCg+@ZL9|pyIa<*j}0l{U5MH-y@I{34)re!v)}^i;{"
    "93dXVxyVUHfwS!KK{W1H3$VzCXDbs(8MmC(XvJJd^mkkbfJgeWjF7OQ`d!89t-1(;v+l4bI-0E15WNFTNG$yqc}4IdHk0>R>"
    "CY=Z1&9z&|&2uPgEJ);uaqf3}30<2Q&N^rA!D=(}QcK6IdE$@m{jTvDkSJ;*^X?D@!@2kBLYFQk8iUvBt670edjv+p}cA8?6"
    "(A0X$2XGgN$PW2}oA6AeLZq$XU_>eZAdaE_(6Iz~&JouR(AD*j2&yu44y+o_7gTrcSKo8=05Y4`zv9)xvFE+0rX3MQUmzv$h"
    "+g@9P{^g<G#El_mEu6r<hx!-JeSVzT6rX(X^9^>j)Y<7dHGCU+(h7XW^8AO1#7Jwu2hUc4b6Loj@9Fcqcg0`DdJX$)4PYIue"
    "nxzHz=@T*=7LRc$%p7u^sd$E2f=Wp_BPd+4`yOuAh8I87Xh3zPy4zO<c!}s@``)Ei{>sq|5Y*Tgw1~BOg*^Xo!XR-XOAd9H="
    "zSojo5=P1<<AQ#Q25UQva1zT)+z~w^$m^JiZjI836Wes5P(AyBD0@0za~X^$5j!d^L-}U`lTHB*&(XBZrl{AMo!3+SGy?@EN"
    "WCj24y9HLI7M&7LQ1h!?q%#Q6)~+qT5{z%6D24{BQtp6^-EnYYcThq<YpBfzpCbJ7I(@2-7v7i@EdYbW6HY4mC}Idl1uzI(#"
    "XxoFHN>P#pa6#~w~eC;y>ndz$H^K0x(K<@@Uch(21C%wX~Tn4=yg=WXscG~hD!PrUB4&%(m6YvLrx9eP00d1{9Pg@?Y#}cP>"
    "YQjvdarrEs!Gl@U{=VF`2fcC88Da!+X#)1^+tKq<cc)>0PV#>bSk$g)zY|*zFK(sU^Y~HiH4MF8GUuL0o0@QD48vwwFMH_@G"
    "s;x7(2v>S$Xs{~HV+HfYo2IID0%9Je#TJ?>XN_ru{Go|+DToDL6b|NFEz05PCWIM91e#oL*YsB{q&(ZL>g7L-@|Rue!jV%$V"
    "qRJFTnFI@%xEbhN+#K(b{nM+=qV0tuOwf!?(V&*RoX-35NqwXu)~n*kTQHiE7<;?!N(M3;DePHuQiuh1K;jaG^SJsN`k8e|h"
    "2Rj8S>C%BLwaI(^-8)^bH+dm(!*p{B@PIC*y$y%l<Yk9`4pUzQHw4Ht^Qui?b+Jb1m<{xnN4IlftB7<fjJ+v)q!C-wa(HMt}"
    "C>;ngTpb<OiC3<V^$OYB|$%9E~NH>D_iSv>)Z@=Q1TJ#L<nbQvsB8Qgn%op}PFM8@Z^hkxQ_h`f}l9}O?pS^bZh(j7+%d)B5"
    "I~+X0Z2On?S`z)wT5S0Xd`BK7#^kz>#-S1%IYysXnlpzIyZ6{KF2B8Yg6H<pFZLVH8uqQEj-+d!c^F<~B6nTrMP|$s*@Yi%w"
    "WlTQ@*}l*6aB)z8T7V1(@$%F^?qn3=MDg~$`jxfoH?1t;un2Q81owSH<EyQkQ2Ys+a&7yo{gNB9Su2%y|2-k=k)A@70)uWnU"
    "6UCPvW-_U%oy~KD@T?n?W8nhxg4m^8q<HHv%8a*!$|TXBgUJsK*n)>k4z%2E}D2xxSJ<B0Ky}ft%y%@mY+0=71@jMIJo`gR$"
    "i2PH=s+$X;tek5K?U`U4*I<*eVBlOl@hI|2ImOxO{=6h5NIBj{Z|XdT<m0Fp)x+Dwi$BJU<Lf6dao{izqYgW2rz*8G7^;KM8"
    "B^+jS(0)LiMFF&CP^XOBO=G(TMX66Y(%ZoCzrE%s2cr{viodTDx(u+)@u78VO)=0%J*3y}2+|ZC#AE+Dj21DN%Q?W5Ky6S}W"
    "?xiZd;Vih&k~1#ugo}FSWMY>B-`~)m<$$xlzIW>9Nn$gJSP!D#xxviblRMpXpBEVY!<pOAfjVHe2742AUwh`4iPREz`h@M^c"
    "ORQGXx{F@_P5LE^DMkVM2dn}e~sU5H1;}uN?Yp0A$o(~(1uc)n+v%&jr=@G?qngqGNWg0U)r{|AZL=b?+^VEErO$CuIqP8aO"
    "xekJ_=jjg7aGb{f+MXJ2#x*{x!tNYpKZJ#Nw#doXzOuGVbq6{dA=VyPB1{)ycl&E%(=_2GwMJ0=;kr;uU7a+|qP>pMW3HbE&"
    "J;aew-ak6JrCsC7l*`9^Bl4s3V`_EFpu#rkpj@bR2~o;bvkD^=0a{_yQQxf?@`=?`bua8@DaoLcC5XY$|_`<@naF&Pn}a_rj"
    "y25H=sKo4<+nwXDy@N+|I$2R(c(adnm(PZ%SguexT5xE1F*1NwBJa-QrNrtbMG&Lp9^BmwgxIUa-<urS$#MwS%#U5AYtwCto"
    "ZnUgTbK>~P-j`0?c3M3Jxwi;@&j5p$+-0@<USM^RTzLqG?&0esIQdf`a}b!PQL8GRVNT%QO!Ut|J?MSWC0bJHOzkMcecS1WE"
    ")%2c^o~*N@q*`P>9Zn7!e!3<n|iy4`c$6vQt){N&pgKNB4FK-eIe-CAarc2)$`K#?}2C5>^m23KBf-jDQ3qufF5B2&zuSa_Y"
    "h+iz@vSf_ky(>*1Svq<ZhjdwuD*lUf}LJbaWvxn~dLCiK{<2`{VBdYDGKhQW5G`J$V0^SRccNmVlL$GnaztYU=Dw>$^#K(UF"
    "+mMI)<i(K(ztd6~Q!hOSn^rryLV>nnS0B=!zOx9XD@kHI~bKC!U&QWJUZAG9nPjr-6W-{@&`Ch9v!&U8m>>Vs!Tay_oB^S#t"
    "K^8E=u-nmGhM*Vq>jeRw54>K=)3%03e>51uQF;}{%4wl0HNcx*Ty_pv*+*x}AF1ztPnj9+%zlv9}dz<WVxQxDM*g$P?gI`hH"
    "`w{M~fzM@CLp+GlZ|jK@n$;Qm2BB}isrK|>uHMJpbHTbgH8PZ0rkcL{eTU5%iFs@&^IZbDMm;*EbLvg>IWs=w#g2;TfGhk7y"
    "l?L-w2wIPoG1KS3kJ8!xtP(~vv(kl>xlVl_*-BBaiuo2RLvR-R{vnv8gyh1JzRfglkatgjiW~8KE_?tq}<r+k0!rgpzq|k{}"
    "}bkmzuN(&IK|Ac<0tRhx0qZ`B~h*=qF=Vg7=V9`aT)0ni`B9TkRg>GF+;q-&4BN?_61hMxy&q$>;ss={L2XnqCD?61z}1e~}"
    "n;gYz|2Gq+5qZo#YK2bpV#p&PijRLuN2>p^?wRrcPd&)fvBqV=7l7jf@G+>4_<!EkpZHVwh2#@IcN{nd$GQ}U=B_q4|D0g6j"
    "L>h@aV?Moc2?;y94AN7?>hp4qz=*<_P9fRn%0@0aWx^F(SLmDw#NKK!EeyoG<Rn^XS<YNFl$N{d?$lF}te7lQ&4-`agXI_ZG"
    "?%L#PBsqOidA0=|8BdL}z7ut4o~wX<_0oRnAa{K4Wq;3-5mHY<D_WsT)_3>y;LT9@I*Ys?1@1@b1rm?i`y$SwtMr0H(U_aqe"
    "j0mz)_Jogy-}CpB4dbK5_|ii-N&`&eq>J_a(6ZyDgicEw~J(iKa1hs7hrUWc!!WnQS|Od|Nq@5eD~y@NM^}Ya{C54Q*tfmux"
    "A9lWw%lI*aNLYw~Fl|M+efs6QeZFo4yj9EFGFdZo~TocvTUdxyhYAZX#b2^C9G+8ye+D99olyG2r`=ekWU95ija#2VxnI4@v"
    "2^mLJ_j-^M;qH2D{dw7xHjX5LAIE2Rncbo%2rD~!1Sp9h~HmYYQCP`^h}?*h=I$;{HhnM6*|(;for!^HIQcXrSGFkIvYb>&B"
    "TwSw5;k4BwX#6DuZ9^U&<`)_u2{M!?Tkdq#L&<t!1f>UX5rWifU8aUYmu2mu@J>c>UxEb*~&ovXNjDF82w&SQnZ};IJ_V%Ao"
    "UDm#|9x-VR4z%iK=wdj}v&r-_-?1LU>@}*B$Te`!#+kn)gSFMiSl`uJbrcPbe}vY8Z8|;J@LXsqI=GA(rY(QZ#Fm1r?QJR2p"
    "eNd)cOp4vA9qwGcKgAk1)Ql(zNVrz`FBw3(9an5eQ_UL={Jx)i6>^g?obPvZ6-0VHG$J*^17G})SJQB(vCZeg84>bFXYD6P<"
    "r5b_I-5&;SROy_i-Yv=%csNrze7C2RC~bD!rS!%PjPo8TA@7=WH}94jk5?4g1NJ$KYN63A_r{cY|>I1bV%R7&WJ8Oj=@0jVO"
    "BW2ljodh;1Of^&&Vj4t-o2ZGYa8+&-~_`G>W^oKb^#onwAVtY)8^d80@m+R}hC{kf}nh|U1k{~cj|2&axV!Jfkb__NqKQ`RH"
    "?i^-3=0nD1<91B1D>uk6eEuXv@jB7CG6s2D$md_6B|B>LcTKIjSo<o8@lEYKjU(w$8ImjU&CNlqxfIs9y06pXmea9KV-T4or"
    "Z)njg`01WRZ?#UpD_`!A1Zv<?OGl{R)9CG<>;I`an+zV*fu-<2e62_`eYYFOvlsC72s!i@d7Zrxwe}}x&pr+93IM03R~+&Ht"
    "Tv7`=J?<CdKhuqU&!u>8=&bMsT&SGHv?SB-_QO%_%vK5uWxCL_EPIQkrQ4GnThe)mm1Mh-@lxxO<zM_p3WTL%Y7H_I&H~J&M"
    "%2!M&R=p^zXi}GY%g+i)^8`wWjX4#=<xF7^d%v9#bpI%?0BTaFtw-rUsp9sPhAP;Klrs28aFWe-b?D{j_$h0Lv9`$zA-Mil3"
    "8-Lk_Le;b8T9Q+f&N)U(EXzR<Sw720qoocov=npp1~$(?uT&J6aou;!7;^!@0@OY$OPMi=uH_MTT<mSF$GHQ>msItTrmLfza"
    "=PFnBbv+?h?`2X)r0R~0KJAI!(uaO8(VzB8hy=nPi$A6f8orT&<4)1;BVm9*As;Y~rl&o_q{maOq^ykGgm@`|QIRE>7YLN^k"
    "pF0>gb4ZDo^eDZY>&wx|tJIvRA@m_NiE9SuKL2DF<Nn;m)ZXlnh|3OXFw(hpt*k?im!>xgcZgq07xPUQ`^*sfuIIl{<9%FA="
    "OAKZ74Z%(|LrS|2&K0r2g#kY@U(rf)0Pb@T}(9dds8%e1iCe<hI8#EF+M^K4xsnxi@tO&?PC59%tp_p"
)


@st.cache_data(show_spinner=False)
def load_embedded_data() -> pd.DataFrame:
    raw = zlib.decompress(base64.b85decode(_EMBEDDED_GOLD_B85))
    count = len(raw) // 4
    deltas = struct.unpack(f"<{count}i", raw)
    prices = np.cumsum(deltas, dtype=np.int64) / 10.0
    dates = pd.date_range(start=_EMBEDDED_START_DATE, periods=count, freq="D")
    df = pd.DataFrame({"Gold Price per Gram": prices}, index=dates)
    df.index.name = "Date"
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live_gold_updates(after_date: pd.Timestamp) -> pd.DataFrame:
    """Optionally fetch recent gold futures (GC=F) and USD/KHR rate from Yahoo Finance."""
    headers = {"User-Agent": "Mozilla/5.0"}
    gold_url = "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?range=2y&interval=1d"
    fx_url = "https://query1.finance.yahoo.com/v8/finance/chart/USDKHR=X?range=2y&interval=1d"

    gold_res = requests.get(gold_url, headers=headers, timeout=6).json()
    fx_res = requests.get(fx_url, headers=headers, timeout=6).json()

    g_result = gold_res["chart"]["result"][0]
    g_ts = g_result["timestamp"]
    g_close = g_result["indicators"]["quote"][0]["close"]
    g_series = pd.Series(
        g_close,
        index=pd.to_datetime(g_ts, unit="s").normalize(),
        name="gold_usd_oz",
    ).dropna()

    fx_result = fx_res["chart"]["result"][0]
    fx_ts = fx_result["timestamp"]
    fx_close = fx_result["indicators"]["quote"][0]["close"]
    fx_series = pd.Series(
        fx_close,
        index=pd.to_datetime(fx_ts, unit="s").normalize(),
        name="usdkhr",
    ).dropna()

    merged = pd.concat([g_series, fx_series], axis=1).sort_index().ffill().dropna()
    merged = merged[merged.index > after_date]
    if merged.empty:
        return pd.DataFrame(columns=["Gold Price per Gram"])

    # Convert USD per troy ounce (31.1034768 g) to KHR per gram
    khr_per_gram = (merged["gold_usd_oz"] * merged["usdkhr"]) / 31.1034768
    live_df = pd.DataFrame({"Gold Price per Gram": khr_per_gram.round(1)})
    live_df.index.name = "Date"
    return live_df


@st.cache_data(show_spinner=False)
def forecast_gold_prices(
    prices: tuple[float, ...],
    n_days: int,
    window: int = 60,
    alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy 60-day Autoregressive Ridge Regression model on log-prices.
    Produces point forecasts plus 90% confidence interval bounds.
    """
    y_log = np.log(np.asarray(prices, dtype=np.float64))
    n = len(y_log)
    X = np.empty((n - window, window + 1), dtype=np.float64)
    y = np.empty(n - window, dtype=np.float64)

    for i in range(window, n):
        base = y_log[i - 1]
        X[i - window, :window] = y_log[i - window : i] - base
        X[i - window, window] = 1.0
        y[i - window] = y_log[i] - base

    reg = np.eye(window + 1, dtype=np.float64) * alpha
    reg[-1, -1] = 0.0  # Do not regularize bias term
    weights = np.linalg.solve(X.T @ X + reg, X.T @ y)

    residuals = y - X @ weights
    sigma = float(np.std(residuals))

    buffer = list(y_log[-window:])
    preds = np.empty(n_days, dtype=np.float64)
    lows = np.empty(n_days, dtype=np.float64)
    highs = np.empty(n_days, dtype=np.float64)

    for step in range(n_days):
        base = buffer[-1]
        features = np.empty(window + 1, dtype=np.float64)
        features[:window] = np.asarray(buffer[-window:], dtype=np.float64) - base
        features[window] = 1.0
        next_log = base + float(features @ weights)
        buffer.append(next_log)

        margin = 1.645 * sigma * np.sqrt(step + 1)
        preds[step] = np.exp(next_log)
        lows[step] = np.exp(next_log - margin)
        highs[step] = np.exp(next_log + margin)

    return preds, lows, highs


# ------------------------------- #
# Header
# ------------------------------- #
st.markdown(
    """
<div class="hero-banner">
    <div class="hero-icon">🪙</div>
    <div>
        <h1 style="margin: 0; font-size: 2rem;">📊 Predicting Gold Price in Cambodia 🇰🇭</h1>
        <p style="margin: 0.35rem 0 0 0; color: #4a4e69; font-size: 1rem;">
            Standalone Gold Price Forecaster (KHR / gram) &amp; Cambodian Gold Unit Converter
        </p>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------- #
# Load Data (Embedded + Optional Live Update)
# ------------------------------- #
df = load_embedded_data()

use_live = st.checkbox(
    "Fetch latest live market prices (Yahoo Finance)",
    value=False,
    help="Appends recent international gold & USD/KHR market prices after the embedded historical dataset.",
)

if use_live:
    try:
        live_df = fetch_live_gold_updates(df.index[-1])
        if not live_df.empty:
            df = pd.concat([df, live_df]).sort_index()
            df = df[~df.index.duplicated(keep="last")]
            st.caption(f"Live market data loaded through **{df.index[-1].date()}**.")
        else:
            st.caption("Embedded dataset is already up to date.")
    except Exception:
        st.warning("Could not reach live market feed — using built-in historical dataset.")

# ------------------------------- #
# Forecasting Section
# ------------------------------- #
st.subheader("📈 Gold Price Forecast")

n_days = st.slider("Select number of days to forecast", 1, 30, 7)

preds, lows, highs = forecast_gold_prices(
    tuple(df["Gold Price per Gram"].tolist()),
    n_days=n_days,
)

last_date = df.index[-1]
latest_price = float(df["Gold Price per Gram"].iloc[-1])
future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, n_days + 1)]

result_df = pd.DataFrame(
    {
        "Date": future_dates,
        "Predicted Price (KHR)": preds,
        "Low 90% CI (KHR)": lows,
        "High 90% CI (KHR)": highs,
    }
).set_index("Date")

predicted_price = float(result_df["Predicted Price (KHR)"].iloc[-1])
per_gram_diff = predicted_price - latest_price
per_gram_pct = (per_gram_diff / latest_price) * 100 if latest_price > 0 else 0.0

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Last Historical Date", str(last_date.date()))
with m2:
    st.metric("Latest Price (KHR/g)", f"{latest_price:,.2f} KHR")
with m3:
    st.metric(
        f"Forecast in {n_days} Day{'s' if n_days > 1 else ''}",
        f"{predicted_price:,.2f} KHR",
        delta=f"{per_gram_pct:+.2f}%",
    )

st.dataframe(
    result_df.style.format(
        {
            "Predicted Price (KHR)": "{:,.2f}",
            "Low 90% CI (KHR)": "{:,.2f}",
            "High 90% CI (KHR)": "{:,.2f}",
        }
    ),
    use_container_width=True,
)

# ------------------------------- #
# Price Trend Visualization
# ------------------------------- #
st.subheader("📊 Price Trend Visualization")

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Gold Price per Gram"],
        mode="lines",
        name="Historical Prices",
        line=dict(color="#EF9595", width=2),
    )
)

# 90% Confidence Interval shaded area
fig.add_trace(
    go.Scatter(
        x=list(result_df.index) + list(result_df.index[::-1]),
        y=list(result_df["High 90% CI (KHR)"]) + list(result_df["Low 90% CI (KHR)"][::-1]),
        fill="toself",
        fillcolor="rgba(234, 55, 136, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        name="90% Confidence Band",
    )
)

# Connect forecast smoothly from last historical point
forecast_x = [last_date] + list(result_df.index)
forecast_y = [latest_price] + list(result_df["Predicted Price (KHR)"])

fig.add_trace(
    go.Scatter(
        x=forecast_x,
        y=forecast_y,
        mode="lines+markers",
        name="Forecasted Prices",
        line=dict(color="#EA3788", width=2.5, dash="dash"),
    )
)

fig.update_layout(
    title="Gold Price (KHR) Trend",
    xaxis_title="Date",
    yaxis_title="Price per Gram (KHR)",
    template="plotly_white",
    height=500,
    plot_bgcolor="#fff8f7",
    paper_bgcolor="#fff8f7",
    legend=dict(x=0, y=1),
    xaxis=dict(
        rangeselector=dict(
            buttons=[
                dict(count=7, label="1W", step="day", stepmode="backward"),
                dict(count=1, label="1M", step="month", stepmode="backward"),
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all"),
            ]
        ),
        rangeslider=dict(visible=True),
        type="date",
    ),
)

st.plotly_chart(fig, use_container_width=True)

# ------------------------------- #
# Gold Unit Converter
# ------------------------------- #
st.subheader("⚖️ Gold Unit Converter (to Grams)")

unit_options = {
    "Gram": 1.0,
    "Chi (ចី)": 3.75,
    "Damlung (ដំលូង)": 37.5,
    "Ounce (អោន)": 28.3495,
    "Kilogram (គីឡូក្រាម)": 1000.0,
}

col1, col2 = st.columns(2)

with col1:
    unit_from = st.selectbox("Convert from", list(unit_options.keys()))
    quantity = st.number_input("Enter amount", min_value=0.0, value=1.0, step=0.1)

converted_grams = quantity * unit_options[unit_from]

with col2:
    st.metric("Converted Weight (grams)", f"{converted_grams:,.2f} g")

total_price_today = latest_price * converted_grams
st.success(f"At {latest_price:,.2f} KHR/gram, this equals **{total_price_today:,.0f} KHR**")

total_price_future = predicted_price * converted_grams
price_diff = total_price_future - total_price_today
pct_diff = ((price_diff / total_price_today) * 100) if total_price_today > 0 else 0.0
diff_status = "increase 📈" if price_diff > 0 else "decrease 📉" if price_diff < 0 else "no change ➡️"

st.info(
    f"On **{result_df.index[-1].date()}**, at {predicted_price:,.2f} KHR/gram, "
    f"your gold would be worth **{total_price_future:,.0f} KHR**."
)

st.metric(
    label=f"Difference from today ({diff_status})",
    value=f"{price_diff:,.0f} KHR",
    delta=f"{pct_diff:+.2f} %",
)

# ------------------------------- #
# Footer
# ------------------------------- #
st.markdown("---")
st.caption("Built with Streamlit • 60-day Autoregressive Ridge Forecast • No external model or CSV files required.")
