# RULEOPS — A-String Generation Inventory

This document lists the complete curated payload inventory used by the RULEST Stage-S A-string family. The payload values and Unicode code-point mappings are reproduced from the generator data; only the explanatory text and section labels have been translated into English.

**Current source:** RULEOPS Stage-S A-string generator (Hashcat 8.1-valid positional expansion).

**Source files:**
- `RULEOPS/rulest/a_string_family.py`
- `RULEOPS/rulest/a_string_unicode_data.py`

## 1. Generator Structure

The generator builds four main payload queues:

- **`text`** — common passwords, words, keyboard sequences, years, dates and phrases.
- **`emoji`** — manually curated emoji seeds, composed sequences and emoji code points.
- **`symbols`** — Unicode symbol code points and a manually curated typographic list.
- **`scripts`** — letter and character code points from multiple writing systems.

The rotation schedule is exactly:

```text
text -> emoji -> emoji -> emoji -> symbols -> scripts -> (repeat)
```

This assigns three `emoji` entries, one `symbols` entry and one `scripts` entry for every `text` entry. Once a queue is exhausted, that group is skipped.

## 2. Filtering and Deduplication

Each payload is encoded as UTF-8. The generator retains only payloads that meet all of these conditions:

- Length from 1 to 31 bytes.
- No NUL byte (`0x00`).
- Unique within its own group, followed by global deduplication when the queues are merged.

The code-point lists are frozen in `a_string_unicode_data.py`; they are not scanned dynamically during generation.

## 3. Counts

| Source collection | Source entries |
|---|---:|
| `_COMMON_STRINGS` | 312 |
| `_KEYBOARD_AND_SEQUENCE_STRINGS` | 63 |
| `_COMMON_YEAR_STRINGS` | 137 years (1900–2036 inclusive) |
| `_COMMON_DATE_STRINGS` | 64 |
| `_POPULAR_PHRASES` | 138 |
| `_EMOJI_STRINGS` | 78 |
| `_COMPOSED_EMOJI_STRINGS` | 59 |
| `EMOJI_CODEPOINTS` | 2,733 code points |
| `_UNICODE_SYMBOLS` | 74 |
| `SYMBOL_CODEPOINTS` | 1,200 code points |
| `SCRIPT_CODEPOINTS` | 1,200 code points |

After deduplication within each group: `text=690`, `emoji=2,799`, `symbols=1,235`, and `scripts=1,200`.

After rotation and global deduplication, the generator produces **5,775 unique UTF-8 payloads**. Hashcat 8.1 validates A-string positions in bytes: for a payload of `L` bytes, legal insertion positions are `0` through `36 − L`, plus append `z`. The complete inventory therefore contains **196,810 valid positional rules**.

4. Terminal A-String Chain Policy

Stage S continues to evaluate standalone A-string insertion rules. Bloom-positive A-string atoms promoted to Stage 2 and the Stage-3 genetic algorithm are normalized to terminal position when incorporated into composite chains. Newly generated A-containing chains place ordinary rule operations first and A-string insertion operations at the end, preventing subsequent truncation or overwrite operations such as x or O from modifying the inserted text.

Existing imported seed chains and composite pool entries are normalized rather than rejected solely because an A-string operation was originally non-terminal. Normalization moves A-string operations after ordinary operations while preserving the relative order of operations within each group. This changes their relative execution order where necessary to enforce terminal-A semantics.

The same normalization policy applies to Stage-2 chain construction, GA population pool preparation, mutation and crossover. When an A atom is introduced before an existing ordinary-operation suffix, the ordinary operations are retained and placed before the A-string insertion instead of being discarded or silently lost.

Hashcat validation and the maximum 31-operation limit are enforced on the resulting normalized chains. Ordinary-only chains retain their original operation order and semantics.

## 5. Complete Group Lists

The following blocks preserve every value from the exported generator inventory. Plain-text payloads are listed as-is; Unicode collections include both the `U+XXXX` identifier and the corresponding character.

### Text / Common Strings — common passwords and words (312 source entries; source: `_COMMON_STRINGS`)

```text
password
Password
PASSWORD
pass
Pass
PASS
admin
Admin
ADMIN
administrator
root
ROOT
user
User
USER
login
Login
LOGIN
welcome
Welcome
WELCOME
letmein
secret
Secret
SECRET
qwerty
QWERTY
qwertyuiop
abc123
abc12345
password1
password123
p@ssw0rd
p@ssword
passw0rd
pass123
iloveyou
trustno1
sunshine
shadow
master
dragon
monkey
football
baseball
princess
michael
jordan
charlie
ashley
daniel
jessica
thomas
jennifer
hunter
soccer
hockey
batman
superman
starwars
pokemon
matrix
hello
Hello
HELLO
world
World
WORLD
computer
internet
access
freedom
whatever
cheese
pepper
cheeseburger
summer
Summer
SUMMER
winter
Winter
WINTER
spring
Spring
autumn
family
family123
flower
flowers
purple
orange
silver
golden
lucky
angel
angels
lovely
sunshine1
welcome1
welcome123
changeme
default
test
Test
TEST
testing
guest
Guest
GUEST
server
database
oracle
postgres
support
security
secure
secret123
qwerty123
qazwsx
zxcvbn
asdfgh
1q2w3e4r
1qaz2wsx
qazwsx123
letmein123
iloveyou1
monkey123
dragon123
master123
football1
baseball1
baseball123
soccer123
hockey123
sunshine123
princess1
starwars1
pokemon1
batman1
superman1
shadow1
killer123
computer123
pass1
pass1234
pass12345
password!
Password!
password!
password@
Password@
admin123
Admin123
administrator123
root123
welcome!
Welcome!
welcome!
secret!
Secret!
test123
test1234
test12345
qwerty1
qwerty12
qwerty1234
qwerty!
123qwe
123abc
abcdef
abcdefg
abcdef123
letmein!
iloveyou!
changeme1
default1
user123
user1
guest123
company
company1
business
marketing
finance
manager
manager1
service
customer
client
employee
masterkey
access1
login123
login1
system
system1
network
network1
windows
Windows
WINDOWS
linux
Linux
LINUX
ubuntu
Ubuntu
apple
Apple
APPLE
google
Google
GOOGLE
microsoft
Microsoft
amazon
Amazon
facebook
twitter
instagram
youtube
tiktok
netflix
spotify
minecraft
football
basketball
baseball
soccer
tennis
golf
cricket
newyork
london
paris
berlin
tokyo
sydney
chicago
dallas
boston
canada
america
America
USA
canada1
mexico
australia
england
ireland
france
germany
january
february
march
april
may
june
july
august
september
october
november
december
jan
feb
mar
apr
jun
jul
aug
sep
oct
nov
dec
monday
tuesday
wednesday
thursday
friday
saturday
sunday
mon
tue
wed
thu
fri
sat
sun
weekday
weekend
holiday
christmas
halloween
birthday
winter2025
summer2025
spring2025
autumn2025
newyear
newyear1
password2024
password2025
password2026
admin2024
admin2025
admin2026
welcome2024
welcome2025
welcome2026
qwerty2024
qwerty2025
qwerty2026
```

### Text / Keyboard and Sequences — keyboard patterns and sequences (63 source entries; source: `_KEYBOARD_AND_SEQUENCE_STRINGS`)

```text
123456
1234567
12345678
123456789
1234567890
012345
0123456789
987654321
9876543210
111111
11111111
000000
00000000
121212
123123
123321
112233
11223344
654321
54321
543210
666666
7777777
88888888
999999
0000
1111
2222
3333
4444
5555
6666
7777
8888
9999
qwertyuiop
asdfghjkl
zxcvbnm
qweasd
qazwsx
1q2w3e4r
1qaz2wsx
qwerty123
asdf1234
abc123
abc1234
abc12345
passw0rd
P@ssw0rd
P@ssword
p@ssword
p@ssw0rd
!@#$%^
!@#$%^&*
!@#$
!@#$%
!!!
!!
@@@
###
123!
1234!
12345!
```

### Text / Years — years (137 entries; source: `_COMMON_YEAR_STRINGS`)

```text
1900
1901
1902
1903
1904
1905
1906
1907
1908
1909
1910
1911
1912
1913
1914
1915
1916
1917
1918
1919
1920
1921
1922
1923
1924
1925
1926
1927
1928
1929
1930
1931
1932
1933
1934
1935
1936
1937
1938
1939
1940
1941
1942
1943
1944
1945
1946
1947
1948
1949
1950
1951
1952
1953
1954
1955
1956
1957
1958
1959
1960
1961
1962
1963
1964
1965
1966
1967
1968
1969
1970
1971
1972
1973
1974
1975
1976
1977
1978
1979
1980
1981
1982
1983
1984
1985
1986
1987
1988
1989
1990
1991
1992
1993
1994
1995
1996
1997
1998
1999
2000
2001
2002
2003
2004
2005
2006
2007
2008
2009
2010
2011
2012
2013
2014
2015
2016
2017
2018
2019
2020
2021
2022
2023
2024
2025
2026
2027
2028
2029
2030
2031
2032
2033
2034
2035
2036
```

### Text / Dates — dates and short date patterns (64 source entries; source: `_COMMON_DATE_STRINGS`)

```text
0101
0102
0115
0214
0229
0308
0317
0401
0501
0525
0601
0701
0704
0714
0808
0901
0911
1001
1031
1101
1111
1125
1224
1225
1230
1231
0101
1402
1703
2501
3110
2412
2512
3112
01011990
01011995
01011999
01012000
01012001
01012010
01012020
01012021
01012022
01012023
01012024
01012025
01012026
12251990
12252000
12252024
12311999
12312000
12312024
19900101
19991231
20000101
20100101
20200101
20210101
20220101
20230101
20240101
20250101
20260101
```

### Text / Popular Phrases — common phrases and language variants (138 source entries; source: `_POPULAR_PHRASES`)

```text
hello world
i love you
love you
happy birthday
happy new year
merry christmas
thank you
good morning
good night
best friend
welcome home
open sesame
let me in
i love u
iloveyouforever
forever yours
truly yours
no password
no entry
live laugh love
life is good
lovely day
beautiful day
forever love
justin bieber
one direction
starbucks coffee
god bless
in god we trust
love forever
my password
my secret
top secret
welcome back
see you later
good luck
have a nice day
bonjour tout le monde
buenos dias
buenas noches
te quiero
passwort vergessen
bienvenido a casa
mot de passe
привет мир
я тебя люблю
добро пожаловать
你好世界
我爱你
欢迎回来
こんにちは世界
ありがとう
안녕하세요
사랑해
환영합니다
مرحبا بالعالم
السلام عليكم
كلمة السر
नमस्ते दुनिया
שלום עולם
ברוך הבא
გამარჯობა მსოფლიო
iloveyou2
iloveyou123
loveyou
forever123
mypassword
mypassword1
changeme123
defaultpassword
adminadmin
administrator1
rootroot
passw0rd123
p@ssword123
password!
password@
password#
password123!
welcomehome
welcome2025
welcome2026
hello123
hello1234
world123
freedom123
freedom2024
freedom2025
sunshine2024
sunshine2025
football2024
football2025
baseball2024
baseball2025
soccer2024
trustnoone
masterkey1
superuser
sysadmin
qwerty!@#
qwerty2023
monkey2024
dragon2024
princess2024
shadow2024
sunshine!
letmein!1
iloveyou!1
bonjour
hola
gracias
tequiero
amor
passwort
contrasena
bienvenido
motdepasse
senha
benvenuto
salut
hola123
gracias123
привет
здравствуйте
любовь
пароль
пароль123
你好
密码
欢迎
さようなら
パスワード
비밀번호
مرحبا
नमस्ते
שלום
ברוך הבא
გამარჯობა
```

### Emoji / Manual — manually curated emoji (78 source entries; source: `_EMOJI_STRINGS`)

```text
😀
😂
🤣
😊
😍
🥰
😘
😎
😭
😇
😈
🤔
😴
😜
🤗
🤩
😡
🥳
😱
💀
❤️
🧡
💛
💚
💙
💜
🖤
🤍
🩷
💕
💖
💗
💘
💝
💯
💪
🙏
👍
👏
🙌
🔥
✨
⭐
🌟
⚡
💥
🎉
🎂
🎁
🎄
🌈
☀️
🌙
🌹
🍀
🐱
🐶
🚀
🌍
☕
✅
❌
❗
❓
👑
💎
🔒
🔑
💻
📱
❤️❤️
😂😂
🔥🔥
😊😊
💯💯
✨✨
👍👍
🙏🙏
```

### Emoji / Composed — composed emoji, flags, families and skin-tone variants (59 source entries; source: `_COMPOSED_EMOJI_STRINGS`)

```text
🫶
🫡
🫠
🥹
🫶🏻
🫶🏼
🫶🏽
🫶🏾
🫶🏿
👍🏻
👍🏼
👍🏽
👍🏾
👍🏿
🙏🏻
🙏🏼
🙏🏽
🙏🏾
🙏🏿
👋🏻
👋🏼
👋🏽
👋🏾
👋🏿
👨‍👩‍👧‍👦
👩‍👩‍👧‍👦
👨‍👨‍👧‍👦
👨‍👩‍👦
👨‍👩‍👧
👩‍💻
👨‍💻
🧑‍💻
👩‍🚀
👨‍🚀
🧑‍🚀
🏳️‍🌈
🏴‍☠️
🇺🇸
🇬🇧
🇩🇪
🇫🇷
🇳🇱
🇵🇱
🇪🇸
🇮🇹
🇯🇵
🇨🇦
🇦🇺
🇧🇷
🇮🇳
🇺🇦
🇺🇳
❤️‍🔥
❤️‍🩹
👁️‍🗨️
☝️
✌️
☝🏻
✌🏻
```

### Emoji / Unicode Code Points — characters from the frozen Unicode set (2,733 code points; source: `EMOJI_CODEPOINTS`)

```text
U+2600	☀
U+2601	☁
U+2602	☂
U+2603	☃
U+2604	☄
U+2605	★
U+2606	☆
U+2607	☇
U+2608	☈
U+2609	☉
U+260A	☊
U+260B	☋
U+260C	☌
U+260D	☍
U+260E	☎
U+260F	☏
U+2610	☐
U+2611	☑
U+2612	☒
U+2613	☓
U+2614	☔
U+2615	☕
U+2616	☖
U+2617	☗
U+2618	☘
U+2619	☙
U+261A	☚
U+261B	☛
U+261C	☜
U+261D	☝
U+261E	☞
U+261F	☟
U+2620	☠
U+2621	☡
U+2622	☢
U+2623	☣
U+2624	☤
U+2625	☥
U+2626	☦
U+2627	☧
U+2628	☨
U+2629	☩
U+262A	☪
U+262B	☫
U+262C	☬
U+262D	☭
U+262E	☮
U+262F	☯
U+2630	☰
U+2631	☱
U+2632	☲
U+2633	☳
U+2634	☴
U+2635	☵
U+2636	☶
U+2637	☷
U+2638	☸
U+2639	☹
U+263A	☺
U+263B	☻
U+263C	☼
U+263D	☽
U+263E	☾
U+263F	☿
U+2640	♀
U+2641	♁
U+2642	♂
U+2643	♃
U+2644	♄
U+2645	♅
U+2646	♆
U+2647	♇
U+2648	♈
U+2649	♉
U+264A	♊
U+264B	♋
U+264C	♌
U+264D	♍
U+264E	♎
U+264F	♏
U+2650	♐
U+2651	♑
U+2652	♒
U+2653	♓
U+2654	♔
U+2655	♕
U+2656	♖
U+2657	♗
U+2658	♘
U+2659	♙
U+265A	♚
U+265B	♛
U+265C	♜
U+265D	♝
U+265E	♞
U+265F	♟
U+2660	♠
U+2661	♡
U+2662	♢
U+2663	♣
U+2664	♤
U+2665	♥
U+2666	♦
U+2667	♧
U+2668	♨
U+2669	♩
U+266A	♪
U+266B	♫
U+266C	♬
U+266D	♭
U+266E	♮
U+266F	♯
U+2670	♰
U+2671	♱
U+2672	♲
U+2673	♳
U+2674	♴
U+2675	♵
U+2676	♶
U+2677	♷
U+2678	♸
U+2679	♹
U+267A	♺
U+267B	♻
U+267C	♼
U+267D	♽
U+267E	♾
U+267F	♿
U+2680	⚀
U+2681	⚁
U+2682	⚂
U+2683	⚃
U+2684	⚄
U+2685	⚅
U+2686	⚆
U+2687	⚇
U+2688	⚈
U+2689	⚉
U+268A	⚊
U+268B	⚋
U+268C	⚌
U+268D	⚍
U+268E	⚎
U+268F	⚏
U+2690	⚐
U+2691	⚑
U+2692	⚒
U+2693	⚓
U+2694	⚔
U+2695	⚕
U+2696	⚖
U+2697	⚗
U+2698	⚘
U+2699	⚙
U+269A	⚚
U+269B	⚛
U+269C	⚜
U+269D	⚝
U+269E	⚞
U+269F	⚟
U+26A0	⚠
U+26A1	⚡
U+26A2	⚢
U+26A3	⚣
U+26A4	⚤
U+26A5	⚥
U+26A6	⚦
U+26A7	⚧
U+26A8	⚨
U+26A9	⚩
U+26AA	⚪
U+26AB	⚫
U+26AC	⚬
U+26AD	⚭
U+26AE	⚮
U+26AF	⚯
U+26B0	⚰
U+26B1	⚱
U+26B2	⚲
U+26B3	⚳
U+26B4	⚴
U+26B5	⚵
U+26B6	⚶
U+26B7	⚷
U+26B8	⚸
U+26B9	⚹
U+26BA	⚺
U+26BB	⚻
U+26BC	⚼
U+26BD	⚽
U+26BE	⚾
U+26BF	⚿
U+26C0	⛀
U+26C1	⛁
U+26C2	⛂
U+26C3	⛃
U+26C4	⛄
U+26C5	⛅
U+26C6	⛆
U+26C7	⛇
U+26C8	⛈
U+26C9	⛉
U+26CA	⛊
U+26CB	⛋
U+26CC	⛌
U+26CD	⛍
U+26CE	⛎
U+26CF	⛏
U+26D0	⛐
U+26D1	⛑
U+26D2	⛒
U+26D3	⛓
U+26D4	⛔
U+26D5	⛕
U+26D6	⛖
U+26D7	⛗
U+26D8	⛘
U+26D9	⛙
U+26DA	⛚
U+26DB	⛛
U+26DC	⛜
U+26DD	⛝
U+26DE	⛞
U+26DF	⛟
U+26E0	⛠
U+26E1	⛡
U+26E2	⛢
U+26E3	⛣
U+26E4	⛤
U+26E5	⛥
U+26E6	⛦
U+26E7	⛧
U+26E8	⛨
U+26E9	⛩
U+26EA	⛪
U+26EB	⛫
U+26EC	⛬
U+26ED	⛭
U+26EE	⛮
U+26EF	⛯
U+26F0	⛰
U+26F1	⛱
U+26F2	⛲
U+26F3	⛳
U+26F4	⛴
U+26F5	⛵
U+26F6	⛶
U+26F7	⛷
U+26F8	⛸
U+26F9	⛹
U+26FA	⛺
U+26FB	⛻
U+26FC	⛼
U+26FD	⛽
U+26FE	⛾
U+26FF	⛿
U+2700	✀
U+2701	✁
U+2702	✂
U+2703	✃
U+2704	✄
U+2705	✅
U+2706	✆
U+2707	✇
U+2708	✈
U+2709	✉
U+270A	✊
U+270B	✋
U+270C	✌
U+270D	✍
U+270E	✎
U+270F	✏
U+2710	✐
U+2711	✑
U+2712	✒
U+2713	✓
U+2714	✔
U+2715	✕
U+2716	✖
U+2717	✗
U+2718	✘
U+2719	✙
U+271A	✚
U+271B	✛
U+271C	✜
U+271D	✝
U+271E	✞
U+271F	✟
U+2720	✠
U+2721	✡
U+2722	✢
U+2723	✣
U+2724	✤
U+2725	✥
U+2726	✦
U+2727	✧
U+2728	✨
U+2729	✩
U+272A	✪
U+272B	✫
U+272C	✬
U+272D	✭
U+272E	✮
U+272F	✯
U+2730	✰
U+2731	✱
U+2732	✲
U+2733	✳
U+2734	✴
U+2735	✵
U+2736	✶
U+2737	✷
U+2738	✸
U+2739	✹
U+273A	✺
U+273B	✻
U+273C	✼
U+273D	✽
U+273E	✾
U+273F	✿
U+2740	❀
U+2741	❁
U+2742	❂
U+2743	❃
U+2744	❄
U+2745	❅
U+2746	❆
U+2747	❇
U+2748	❈
U+2749	❉
U+274A	❊
U+274B	❋
U+274C	❌
U+274D	❍
U+274E	❎
U+274F	❏
U+2750	❐
U+2751	❑
U+2752	❒
U+2753	❓
U+2754	❔
U+2755	❕
U+2756	❖
U+2757	❗
U+2758	❘
U+2759	❙
U+275A	❚
U+275B	❛
U+275C	❜
U+275D	❝
U+275E	❞
U+275F	❟
U+2760	❠
U+2761	❡
U+2762	❢
U+2763	❣
U+2764	❤
U+2765	❥
U+2766	❦
U+2767	❧
U+2794	➔
U+2795	➕
U+2796	➖
U+2797	➗
U+2798	➘
U+2799	➙
U+279A	➚
U+279B	➛
U+279C	➜
U+279D	➝
U+279E	➞
U+279F	➟
U+27A0	➠
U+27A1	➡
U+27A2	➢
U+27A3	➣
U+27A4	➤
U+27A5	➥
U+27A6	➦
U+27A7	➧
U+27A8	➨
U+27A9	➩
U+27AA	➪
U+27AB	➫
U+27AC	➬
U+27AD	➭
U+27AE	➮
U+27AF	➯
U+27B0	➰
U+27B1	➱
U+27B2	➲
U+27B3	➳
U+27B4	➴
U+27B5	➵
U+27B6	➶
U+27B7	➷
U+27B8	➸
U+27B9	➹
U+27BA	➺
U+27BB	➻
U+27BC	➼
U+27BD	➽
U+27BE	➾
U+27BF	➿
U+1F000	🀀
U+1F001	🀁
U+1F002	🀂
U+1F003	🀃
U+1F004	🀄
U+1F005	🀅
U+1F006	🀆
U+1F007	🀇
U+1F008	🀈
U+1F009	🀉
U+1F00A	🀊
U+1F00B	🀋
U+1F00C	🀌
U+1F00D	🀍
U+1F00E	🀎
U+1F00F	🀏
U+1F010	🀐
U+1F011	🀑
U+1F012	🀒
U+1F013	🀓
U+1F014	🀔
U+1F015	🀕
U+1F016	🀖
U+1F017	🀗
U+1F018	🀘
U+1F019	🀙
U+1F01A	🀚
U+1F01B	🀛
U+1F01C	🀜
U+1F01D	🀝
U+1F01E	🀞
U+1F01F	🀟
U+1F020	🀠
U+1F021	🀡
U+1F022	🀢
U+1F023	🀣
U+1F024	🀤
U+1F025	🀥
U+1F026	🀦
U+1F027	🀧
U+1F028	🀨
U+1F029	🀩
U+1F02A	🀪
U+1F02B	🀫
U+1F030	🀰
U+1F031	🀱
U+1F032	🀲
U+1F033	🀳
U+1F034	🀴
U+1F035	🀵
U+1F036	🀶
U+1F037	🀷
U+1F038	🀸
U+1F039	🀹
U+1F03A	🀺
U+1F03B	🀻
U+1F03C	🀼
U+1F03D	🀽
U+1F03E	🀾
U+1F03F	🀿
U+1F040	🁀
U+1F041	🁁
U+1F042	🁂
U+1F043	🁃
U+1F044	🁄
U+1F045	🁅
U+1F046	🁆
U+1F047	🁇
U+1F048	🁈
U+1F049	🁉
U+1F04A	🁊
U+1F04B	🁋
U+1F04C	🁌
U+1F04D	🁍
U+1F04E	🁎
U+1F04F	🁏
U+1F050	🁐
U+1F051	🁑
U+1F052	🁒
U+1F053	🁓
U+1F054	🁔
U+1F055	🁕
U+1F056	🁖
U+1F057	🁗
U+1F058	🁘
U+1F059	🁙
U+1F05A	🁚
U+1F05B	🁛
U+1F05C	🁜
U+1F05D	🁝
U+1F05E	🁞
U+1F05F	🁟
U+1F060	🁠
U+1F061	🁡
U+1F062	🁢
U+1F063	🁣
U+1F064	🁤
U+1F065	🁥
U+1F066	🁦
U+1F067	🁧
U+1F068	🁨
U+1F069	🁩
U+1F06A	🁪
U+1F06B	🁫
U+1F06C	🁬
U+1F06D	🁭
U+1F06E	🁮
U+1F06F	🁯
U+1F070	🁰
U+1F071	🁱
U+1F072	🁲
U+1F073	🁳
U+1F074	🁴
U+1F075	🁵
U+1F076	🁶
U+1F077	🁷
U+1F078	🁸
U+1F079	🁹
U+1F07A	🁺
U+1F07B	🁻
U+1F07C	🁼
U+1F07D	🁽
U+1F07E	🁾
U+1F07F	🁿
U+1F080	🂀
U+1F081	🂁
U+1F082	🂂
U+1F083	🂃
U+1F084	🂄
U+1F085	🂅
U+1F086	🂆
U+1F087	🂇
U+1F088	🂈
U+1F089	🂉
U+1F08A	🂊
U+1F08B	🂋
U+1F08C	🂌
U+1F08D	🂍
U+1F08E	🂎
U+1F08F	🂏
U+1F090	🂐
U+1F091	🂑
U+1F092	🂒
U+1F093	🂓
U+1F0A0	🂠
U+1F0A1	🂡
U+1F0A2	🂢
U+1F0A3	🂣
U+1F0A4	🂤
U+1F0A5	🂥
U+1F0A6	🂦
U+1F0A7	🂧
U+1F0A8	🂨
U+1F0A9	🂩
U+1F0AA	🂪
U+1F0AB	🂫
U+1F0AC	🂬
U+1F0AD	🂭
U+1F0AE	🂮
U+1F0B1	🂱
U+1F0B2	🂲
U+1F0B3	🂳
U+1F0B4	🂴
U+1F0B5	🂵
U+1F0B6	🂶
U+1F0B7	🂷
U+1F0B8	🂸
U+1F0B9	🂹
U+1F0BA	🂺
U+1F0BB	🂻
U+1F0BC	🂼
U+1F0BD	🂽
U+1F0BE	🂾
U+1F0BF	🂿
U+1F0C1	🃁
U+1F0C2	🃂
U+1F0C3	🃃
U+1F0C4	🃄
U+1F0C5	🃅
U+1F0C6	🃆
U+1F0C7	🃇
U+1F0C8	🃈
U+1F0C9	🃉
U+1F0CA	🃊
U+1F0CB	🃋
U+1F0CC	🃌
U+1F0CD	🃍
U+1F0CE	🃎
U+1F0CF	🃏
U+1F0D1	🃑
U+1F0D2	🃒
U+1F0D3	🃓
U+1F0D4	🃔
U+1F0D5	🃕
U+1F0D6	🃖
U+1F0D7	🃗
U+1F0D8	🃘
U+1F0D9	🃙
U+1F0DA	🃚
U+1F0DB	🃛
U+1F0DC	🃜
U+1F0DD	🃝
U+1F0DE	🃞
U+1F0DF	🃟
U+1F0E0	🃠
U+1F0E1	🃡
U+1F0E2	🃢
U+1F0E3	🃣
U+1F0E4	🃤
U+1F0E5	🃥
U+1F0E6	🃦
U+1F0E7	🃧
U+1F0E8	🃨
U+1F0E9	🃩
U+1F0EA	🃪
U+1F0EB	🃫
U+1F0EC	🃬
U+1F0ED	🃭
U+1F0EE	🃮
U+1F0EF	🃯
U+1F0F0	🃰
U+1F0F1	🃱
U+1F0F2	🃲
U+1F0F3	🃳
U+1F0F4	🃴
U+1F0F5	🃵
U+1F10D	🄍
U+1F10E	🄎
U+1F10F	🄏
U+1F110	🄐
U+1F111	🄑
U+1F112	🄒
U+1F113	🄓
U+1F114	🄔
U+1F115	🄕
U+1F116	🄖
U+1F117	🄗
U+1F118	🄘
U+1F119	🄙
U+1F11A	🄚
U+1F11B	🄛
U+1F11C	🄜
U+1F11D	🄝
U+1F11E	🄞
U+1F11F	🄟
U+1F120	🄠
U+1F121	🄡
U+1F122	🄢
U+1F123	🄣
U+1F124	🄤
U+1F125	🄥
U+1F126	🄦
U+1F127	🄧
U+1F128	🄨
U+1F129	🄩
U+1F12A	🄪
U+1F12B	🄫
U+1F12C	🄬
U+1F12D	🄭
U+1F12E	🄮
U+1F12F	🄯
U+1F130	🄰
U+1F131	🄱
U+1F132	🄲
U+1F133	🄳
U+1F134	🄴
U+1F135	🄵
U+1F136	🄶
U+1F137	🄷
U+1F138	🄸
U+1F139	🄹
U+1F13A	🄺
U+1F13B	🄻
U+1F13C	🄼
U+1F13D	🄽
U+1F13E	🄾
U+1F13F	🄿
U+1F140	🅀
U+1F141	🅁
U+1F142	🅂
U+1F143	🅃
U+1F144	🅄
U+1F145	🅅
U+1F146	🅆
U+1F147	🅇
U+1F148	🅈
U+1F149	🅉
U+1F14A	🅊
U+1F14B	🅋
U+1F14C	🅌
U+1F14D	🅍
U+1F14E	🅎
U+1F14F	🅏
U+1F150	🅐
U+1F151	🅑
U+1F152	🅒
U+1F153	🅓
U+1F154	🅔
U+1F155	🅕
U+1F156	🅖
U+1F157	🅗
U+1F158	🅘
U+1F159	🅙
U+1F15A	🅚
U+1F15B	🅛
U+1F15C	🅜
U+1F15D	🅝
U+1F15E	🅞
U+1F15F	🅟
U+1F160	🅠
U+1F161	🅡
U+1F162	🅢
U+1F163	🅣
U+1F164	🅤
U+1F165	🅥
U+1F166	🅦
U+1F167	🅧
U+1F168	🅨
U+1F169	🅩
U+1F16A	🅪
U+1F16B	🅫
U+1F16C	🅬
U+1F16D	🅭
U+1F16E	🅮
U+1F16F	🅯
U+1F170	🅰
U+1F171	🅱
U+1F172	🅲
U+1F173	🅳
U+1F174	🅴
U+1F175	🅵
U+1F176	🅶
U+1F177	🅷
U+1F178	🅸
U+1F179	🅹
U+1F17A	🅺
U+1F17B	🅻
U+1F17C	🅼
U+1F17D	🅽
U+1F17E	🅾
U+1F17F	🅿
U+1F180	🆀
U+1F181	🆁
U+1F182	🆂
U+1F183	🆃
U+1F184	🆄
U+1F185	🆅
U+1F186	🆆
U+1F187	🆇
U+1F188	🆈
U+1F189	🆉
U+1F18A	🆊
U+1F18B	🆋
U+1F18C	🆌
U+1F18D	🆍
U+1F18E	🆎
U+1F18F	🆏
U+1F190	🆐
U+1F191	🆑
U+1F192	🆒
U+1F193	🆓
U+1F194	🆔
U+1F195	🆕
U+1F196	🆖
U+1F197	🆗
U+1F198	🆘
U+1F199	🆙
U+1F19A	🆚
U+1F19B	🆛
U+1F19C	🆜
U+1F19D	🆝
U+1F19E	🆞
U+1F19F	🆟
U+1F1A0	🆠
U+1F1A1	🆡
U+1F1A2	🆢
U+1F1A3	🆣
U+1F1A4	🆤
U+1F1A5	🆥
U+1F1A6	🆦
U+1F1A7	🆧
U+1F1A8	🆨
U+1F1A9	🆩
U+1F1AA	🆪
U+1F1AB	🆫
U+1F1AC	🆬
U+1F1AD	🆭
U+1F1E6	🇦
U+1F1E7	🇧
U+1F1E8	🇨
U+1F1E9	🇩
U+1F1EA	🇪
U+1F1EB	🇫
U+1F1EC	🇬
U+1F1ED	🇭
U+1F1EE	🇮
U+1F1EF	🇯
U+1F1F0	🇰
U+1F1F1	🇱
U+1F1F2	🇲
U+1F1F3	🇳
U+1F1F4	🇴
U+1F1F5	🇵
U+1F1F6	🇶
U+1F1F7	🇷
U+1F1F8	🇸
U+1F1F9	🇹
U+1F1FA	🇺
U+1F1FB	🇻
U+1F1FC	🇼
U+1F1FD	🇽
U+1F1FE	🇾
U+1F1FF	🇿
U+1F200	🈀
U+1F201	🈁
U+1F202	🈂
U+1F210	🈐
U+1F211	🈑
U+1F212	🈒
U+1F213	🈓
U+1F214	🈔
U+1F215	🈕
U+1F216	🈖
U+1F217	🈗
U+1F218	🈘
U+1F219	🈙
U+1F21A	🈚
U+1F21B	🈛
U+1F21C	🈜
U+1F21D	🈝
U+1F21E	🈞
U+1F21F	🈟
U+1F220	🈠
U+1F221	🈡
U+1F222	🈢
U+1F223	🈣
U+1F224	🈤
U+1F225	🈥
U+1F226	🈦
U+1F227	🈧
U+1F228	🈨
U+1F229	🈩
U+1F22A	🈪
U+1F22B	🈫
U+1F22C	🈬
U+1F22D	🈭
U+1F22E	🈮
U+1F22F	🈯
U+1F230	🈰
U+1F231	🈱
U+1F232	🈲
U+1F233	🈳
U+1F234	🈴
U+1F235	🈵
U+1F236	🈶
U+1F237	🈷
U+1F238	🈸
U+1F239	🈹
U+1F23A	🈺
U+1F23B	🈻
U+1F240	🉀
U+1F241	🉁
U+1F242	🉂
U+1F243	🉃
U+1F244	🉄
U+1F245	🉅
U+1F246	🉆
U+1F247	🉇
U+1F248	🉈
U+1F250	🉐
U+1F251	🉑
U+1F260	🉠
U+1F261	🉡
U+1F262	🉢
U+1F263	🉣
U+1F264	🉤
U+1F265	🉥
U+1F300	🌀
U+1F301	🌁
U+1F302	🌂
U+1F303	🌃
U+1F304	🌄
U+1F305	🌅
U+1F306	🌆
U+1F307	🌇
U+1F308	🌈
U+1F309	🌉
U+1F30A	🌊
U+1F30B	🌋
U+1F30C	🌌
U+1F30D	🌍
U+1F30E	🌎
U+1F30F	🌏
U+1F310	🌐
U+1F311	🌑
U+1F312	🌒
U+1F313	🌓
U+1F314	🌔
U+1F315	🌕
U+1F316	🌖
U+1F317	🌗
U+1F318	🌘
U+1F319	🌙
U+1F31A	🌚
U+1F31B	🌛
U+1F31C	🌜
U+1F31D	🌝
U+1F31E	🌞
U+1F31F	🌟
U+1F320	🌠
U+1F321	🌡
U+1F322	🌢
U+1F323	🌣
U+1F324	🌤
U+1F325	🌥
U+1F326	🌦
U+1F327	🌧
U+1F328	🌨
U+1F329	🌩
U+1F32A	🌪
U+1F32B	🌫
U+1F32C	🌬
U+1F32D	🌭
U+1F32E	🌮
U+1F32F	🌯
U+1F330	🌰
U+1F331	🌱
U+1F332	🌲
U+1F333	🌳
U+1F334	🌴
U+1F335	🌵
U+1F336	🌶
U+1F337	🌷
U+1F338	🌸
U+1F339	🌹
U+1F33A	🌺
U+1F33B	🌻
U+1F33C	🌼
U+1F33D	🌽
U+1F33E	🌾
U+1F33F	🌿
U+1F340	🍀
U+1F341	🍁
U+1F342	🍂
U+1F343	🍃
U+1F344	🍄
U+1F345	🍅
U+1F346	🍆
U+1F347	🍇
U+1F348	🍈
U+1F349	🍉
U+1F34A	🍊
U+1F34B	🍋
U+1F34C	🍌
U+1F34D	🍍
U+1F34E	🍎
U+1F34F	🍏
U+1F350	🍐
U+1F351	🍑
U+1F352	🍒
U+1F353	🍓
U+1F354	🍔
U+1F355	🍕
U+1F356	🍖
U+1F357	🍗
U+1F358	🍘
U+1F359	🍙
U+1F35A	🍚
U+1F35B	🍛
U+1F35C	🍜
U+1F35D	🍝
U+1F35E	🍞
U+1F35F	🍟
U+1F360	🍠
U+1F361	🍡
U+1F362	🍢
U+1F363	🍣
U+1F364	🍤
U+1F365	🍥
U+1F366	🍦
U+1F367	🍧
U+1F368	🍨
U+1F369	🍩
U+1F36A	🍪
U+1F36B	🍫
U+1F36C	🍬
U+1F36D	🍭
U+1F36E	🍮
U+1F36F	🍯
U+1F370	🍰
U+1F371	🍱
U+1F372	🍲
U+1F373	🍳
U+1F374	🍴
U+1F375	🍵
U+1F376	🍶
U+1F377	🍷
U+1F378	🍸
U+1F379	🍹
U+1F37A	🍺
U+1F37B	🍻
U+1F37C	🍼
U+1F37D	🍽
U+1F37E	🍾
U+1F37F	🍿
U+1F380	🎀
U+1F381	🎁
U+1F382	🎂
U+1F383	🎃
U+1F384	🎄
U+1F385	🎅
U+1F386	🎆
U+1F387	🎇
U+1F388	🎈
U+1F389	🎉
U+1F38A	🎊
U+1F38B	🎋
U+1F38C	🎌
U+1F38D	🎍
U+1F38E	🎎
U+1F38F	🎏
U+1F390	🎐
U+1F391	🎑
U+1F392	🎒
U+1F393	🎓
U+1F394	🎔
U+1F395	🎕
U+1F396	🎖
U+1F397	🎗
U+1F398	🎘
U+1F399	🎙
U+1F39A	🎚
U+1F39B	🎛
U+1F39C	🎜
U+1F39D	🎝
U+1F39E	🎞
U+1F39F	🎟
U+1F3A0	🎠
U+1F3A1	🎡
U+1F3A2	🎢
U+1F3A3	🎣
U+1F3A4	🎤
U+1F3A5	🎥
U+1F3A6	🎦
U+1F3A7	🎧
U+1F3A8	🎨
U+1F3A9	🎩
U+1F3AA	🎪
U+1F3AB	🎫
U+1F3AC	🎬
U+1F3AD	🎭
U+1F3AE	🎮
U+1F3AF	🎯
U+1F3B0	🎰
U+1F3B1	🎱
U+1F3B2	🎲
U+1F3B3	🎳
U+1F3B4	🎴
U+1F3B5	🎵
U+1F3B6	🎶
U+1F3B7	🎷
U+1F3B8	🎸
U+1F3B9	🎹
U+1F3BA	🎺
U+1F3BB	🎻
U+1F3BC	🎼
U+1F3BD	🎽
U+1F3BE	🎾
U+1F3BF	🎿
U+1F3C0	🏀
U+1F3C1	🏁
U+1F3C2	🏂
U+1F3C3	🏃
U+1F3C4	🏄
U+1F3C5	🏅
U+1F3C6	🏆
U+1F3C7	🏇
U+1F3C8	🏈
U+1F3C9	🏉
U+1F3CA	🏊
U+1F3CB	🏋
U+1F3CC	🏌
U+1F3CD	🏍
U+1F3CE	🏎
U+1F3CF	🏏
U+1F3D0	🏐
U+1F3D1	🏑
U+1F3D2	🏒
U+1F3D3	🏓
U+1F3D4	🏔
U+1F3D5	🏕
U+1F3D6	🏖
U+1F3D7	🏗
U+1F3D8	🏘
U+1F3D9	🏙
U+1F3DA	🏚
U+1F3DB	🏛
U+1F3DC	🏜
U+1F3DD	🏝
U+1F3DE	🏞
U+1F3DF	🏟
U+1F3E0	🏠
U+1F3E1	🏡
U+1F3E2	🏢
U+1F3E3	🏣
U+1F3E4	🏤
U+1F3E5	🏥
U+1F3E6	🏦
U+1F3E7	🏧
U+1F3E8	🏨
U+1F3E9	🏩
U+1F3EA	🏪
U+1F3EB	🏫
U+1F3EC	🏬
U+1F3ED	🏭
U+1F3EE	🏮
U+1F3EF	🏯
U+1F3F0	🏰
U+1F3F1	🏱
U+1F3F2	🏲
U+1F3F3	🏳
U+1F3F4	🏴
U+1F3F5	🏵
U+1F3F6	🏶
U+1F3F7	🏷
U+1F3F8	🏸
U+1F3F9	🏹
U+1F3FA	🏺
U+1F3FB	🏻
U+1F3FC	🏼
U+1F3FD	🏽
U+1F3FE	🏾
U+1F3FF	🏿
U+1F400	🐀
U+1F401	🐁
U+1F402	🐂
U+1F403	🐃
U+1F404	🐄
U+1F405	🐅
U+1F406	🐆
U+1F407	🐇
U+1F408	🐈
U+1F409	🐉
U+1F40A	🐊
U+1F40B	🐋
U+1F40C	🐌
U+1F40D	🐍
U+1F40E	🐎
U+1F40F	🐏
U+1F410	🐐
U+1F411	🐑
U+1F412	🐒
U+1F413	🐓
U+1F414	🐔
U+1F415	🐕
U+1F416	🐖
U+1F417	🐗
U+1F418	🐘
U+1F419	🐙
U+1F41A	🐚
U+1F41B	🐛
U+1F41C	🐜
U+1F41D	🐝
U+1F41E	🐞
U+1F41F	🐟
U+1F420	🐠
U+1F421	🐡
U+1F422	🐢
U+1F423	🐣
U+1F424	🐤
U+1F425	🐥
U+1F426	🐦
U+1F427	🐧
U+1F428	🐨
U+1F429	🐩
U+1F42A	🐪
U+1F42B	🐫
U+1F42C	🐬
U+1F42D	🐭
U+1F42E	🐮
U+1F42F	🐯
U+1F430	🐰
U+1F431	🐱
U+1F432	🐲
U+1F433	🐳
U+1F434	🐴
U+1F435	🐵
U+1F436	🐶
U+1F437	🐷
U+1F438	🐸
U+1F439	🐹
U+1F43A	🐺
U+1F43B	🐻
U+1F43C	🐼
U+1F43D	🐽
U+1F43E	🐾
U+1F43F	🐿
U+1F440	👀
U+1F441	👁
U+1F442	👂
U+1F443	👃
U+1F444	👄
U+1F445	👅
U+1F446	👆
U+1F447	👇
U+1F448	👈
U+1F449	👉
U+1F44A	👊
U+1F44B	👋
U+1F44C	👌
U+1F44D	👍
U+1F44E	👎
U+1F44F	👏
U+1F450	👐
U+1F451	👑
U+1F452	👒
U+1F453	👓
U+1F454	👔
U+1F455	👕
U+1F456	👖
U+1F457	👗
U+1F458	👘
U+1F459	👙
U+1F45A	👚
U+1F45B	👛
U+1F45C	👜
U+1F45D	👝
U+1F45E	👞
U+1F45F	👟
U+1F460	👠
U+1F461	👡
U+1F462	👢
U+1F463	👣
U+1F464	👤
U+1F465	👥
U+1F466	👦
U+1F467	👧
U+1F468	👨
U+1F469	👩
U+1F46A	👪
U+1F46B	👫
U+1F46C	👬
U+1F46D	👭
U+1F46E	👮
U+1F46F	👯
U+1F470	👰
U+1F471	👱
U+1F472	👲
U+1F473	👳
U+1F474	👴
U+1F475	👵
U+1F476	👶
U+1F477	👷
U+1F478	👸
U+1F479	👹
U+1F47A	👺
U+1F47B	👻
U+1F47C	👼
U+1F47D	👽
U+1F47E	👾
U+1F47F	👿
U+1F480	💀
U+1F481	💁
U+1F482	💂
U+1F483	💃
U+1F484	💄
U+1F485	💅
U+1F486	💆
U+1F487	💇
U+1F488	💈
U+1F489	💉
U+1F48A	💊
U+1F48B	💋
U+1F48C	💌
U+1F48D	💍
U+1F48E	💎
U+1F48F	💏
U+1F490	💐
U+1F491	💑
U+1F492	💒
U+1F493	💓
U+1F494	💔
U+1F495	💕
U+1F496	💖
U+1F497	💗
U+1F498	💘
U+1F499	💙
U+1F49A	💚
U+1F49B	💛
U+1F49C	💜
U+1F49D	💝
U+1F49E	💞
U+1F49F	💟
U+1F4A0	💠
U+1F4A1	💡
U+1F4A2	💢
U+1F4A3	💣
U+1F4A4	💤
U+1F4A5	💥
U+1F4A6	💦
U+1F4A7	💧
U+1F4A8	💨
U+1F4A9	💩
U+1F4AA	💪
U+1F4AB	💫
U+1F4AC	💬
U+1F4AD	💭
U+1F4AE	💮
U+1F4AF	💯
U+1F4B0	💰
U+1F4B1	💱
U+1F4B2	💲
U+1F4B3	💳
U+1F4B4	💴
U+1F4B5	💵
U+1F4B6	💶
U+1F4B7	💷
U+1F4B8	💸
U+1F4B9	💹
U+1F4BA	💺
U+1F4BB	💻
U+1F4BC	💼
U+1F4BD	💽
U+1F4BE	💾
U+1F4BF	💿
U+1F4C0	📀
U+1F4C1	📁
U+1F4C2	📂
U+1F4C3	📃
U+1F4C4	📄
U+1F4C5	📅
U+1F4C6	📆
U+1F4C7	📇
U+1F4C8	📈
U+1F4C9	📉
U+1F4CA	📊
U+1F4CB	📋
U+1F4CC	📌
U+1F4CD	📍
U+1F4CE	📎
U+1F4CF	📏
U+1F4D0	📐
U+1F4D1	📑
U+1F4D2	📒
U+1F4D3	📓
U+1F4D4	📔
U+1F4D5	📕
U+1F4D6	📖
U+1F4D7	📗
U+1F4D8	📘
U+1F4D9	📙
U+1F4DA	📚
U+1F4DB	📛
U+1F4DC	📜
U+1F4DD	📝
U+1F4DE	📞
U+1F4DF	📟
U+1F4E0	📠
U+1F4E1	📡
U+1F4E2	📢
U+1F4E3	📣
U+1F4E4	📤
U+1F4E5	📥
U+1F4E6	📦
U+1F4E7	📧
U+1F4E8	📨
U+1F4E9	📩
U+1F4EA	📪
U+1F4EB	📫
U+1F4EC	📬
U+1F4ED	📭
U+1F4EE	📮
U+1F4EF	📯
U+1F4F0	📰
U+1F4F1	📱
U+1F4F2	📲
U+1F4F3	📳
U+1F4F4	📴
U+1F4F5	📵
U+1F4F6	📶
U+1F4F7	📷
U+1F4F8	📸
U+1F4F9	📹
U+1F4FA	📺
U+1F4FB	📻
U+1F4FC	📼
U+1F4FD	📽
U+1F4FE	📾
U+1F4FF	📿
U+1F500	🔀
U+1F501	🔁
U+1F502	🔂
U+1F503	🔃
U+1F504	🔄
U+1F505	🔅
U+1F506	🔆
U+1F507	🔇
U+1F508	🔈
U+1F509	🔉
U+1F50A	🔊
U+1F50B	🔋
U+1F50C	🔌
U+1F50D	🔍
U+1F50E	🔎
U+1F50F	🔏
U+1F510	🔐
U+1F511	🔑
U+1F512	🔒
U+1F513	🔓
U+1F514	🔔
U+1F515	🔕
U+1F516	🔖
U+1F517	🔗
U+1F518	🔘
U+1F519	🔙
U+1F51A	🔚
U+1F51B	🔛
U+1F51C	🔜
U+1F51D	🔝
U+1F51E	🔞
U+1F51F	🔟
U+1F520	🔠
U+1F521	🔡
U+1F522	🔢
U+1F523	🔣
U+1F524	🔤
U+1F525	🔥
U+1F526	🔦
U+1F527	🔧
U+1F528	🔨
U+1F529	🔩
U+1F52A	🔪
U+1F52B	🔫
U+1F52C	🔬
U+1F52D	🔭
U+1F52E	🔮
U+1F52F	🔯
U+1F530	🔰
U+1F531	🔱
U+1F532	🔲
U+1F533	🔳
U+1F534	🔴
U+1F535	🔵
U+1F536	🔶
U+1F537	🔷
U+1F538	🔸
U+1F539	🔹
U+1F53A	🔺
U+1F53B	🔻
U+1F53C	🔼
U+1F53D	🔽
U+1F53E	🔾
U+1F53F	🔿
U+1F540	🕀
U+1F541	🕁
U+1F542	🕂
U+1F543	🕃
U+1F544	🕄
U+1F545	🕅
U+1F546	🕆
U+1F547	🕇
U+1F548	🕈
U+1F549	🕉
U+1F54A	🕊
U+1F54B	🕋
U+1F54C	🕌
U+1F54D	🕍
U+1F54E	🕎
U+1F54F	🕏
U+1F550	🕐
U+1F551	🕑
U+1F552	🕒
U+1F553	🕓
U+1F554	🕔
U+1F555	🕕
U+1F556	🕖
U+1F557	🕗
U+1F558	🕘
U+1F559	🕙
U+1F55A	🕚
U+1F55B	🕛
U+1F55C	🕜
U+1F55D	🕝
U+1F55E	🕞
U+1F55F	🕟
U+1F560	🕠
U+1F561	🕡
U+1F562	🕢
U+1F563	🕣
U+1F564	🕤
U+1F565	🕥
U+1F566	🕦
U+1F567	🕧
U+1F568	🕨
U+1F569	🕩
U+1F56A	🕪
U+1F56B	🕫
U+1F56C	🕬
U+1F56D	🕭
U+1F56E	🕮
U+1F56F	🕯
U+1F570	🕰
U+1F571	🕱
U+1F572	🕲
U+1F573	🕳
U+1F574	🕴
U+1F575	🕵
U+1F576	🕶
U+1F577	🕷
U+1F578	🕸
U+1F579	🕹
U+1F57A	🕺
U+1F57B	🕻
U+1F57C	🕼
U+1F57D	🕽
U+1F57E	🕾
U+1F57F	🕿
U+1F580	🖀
U+1F581	🖁
U+1F582	🖂
U+1F583	🖃
U+1F584	🖄
U+1F585	🖅
U+1F586	🖆
U+1F587	🖇
U+1F588	🖈
U+1F589	🖉
U+1F58A	🖊
U+1F58B	🖋
U+1F58C	🖌
U+1F58D	🖍
U+1F58E	🖎
U+1F58F	🖏
U+1F590	🖐
U+1F591	🖑
U+1F592	🖒
U+1F593	🖓
U+1F594	🖔
U+1F595	🖕
U+1F596	🖖
U+1F597	🖗
U+1F598	🖘
U+1F599	🖙
U+1F59A	🖚
U+1F59B	🖛
U+1F59C	🖜
U+1F59D	🖝
U+1F59E	🖞
U+1F59F	🖟
U+1F5A0	🖠
U+1F5A1	🖡
U+1F5A2	🖢
U+1F5A3	🖣
U+1F5A4	🖤
U+1F5A5	🖥
U+1F5A6	🖦
U+1F5A7	🖧
U+1F5A8	🖨
U+1F5A9	🖩
U+1F5AA	🖪
U+1F5AB	🖫
U+1F5AC	🖬
U+1F5AD	🖭
U+1F5AE	🖮
U+1F5AF	🖯
U+1F5B0	🖰
U+1F5B1	🖱
U+1F5B2	🖲
U+1F5B3	🖳
U+1F5B4	🖴
U+1F5B5	🖵
U+1F5B6	🖶
U+1F5B7	🖷
U+1F5B8	🖸
U+1F5B9	🖹
U+1F5BA	🖺
U+1F5BB	🖻
U+1F5BC	🖼
U+1F5BD	🖽
U+1F5BE	🖾
U+1F5BF	🖿
U+1F5C0	🗀
U+1F5C1	🗁
U+1F5C2	🗂
U+1F5C3	🗃
U+1F5C4	🗄
U+1F5C5	🗅
U+1F5C6	🗆
U+1F5C7	🗇
U+1F5C8	🗈
U+1F5C9	🗉
U+1F5CA	🗊
U+1F5CB	🗋
U+1F5CC	🗌
U+1F5CD	🗍
U+1F5CE	🗎
U+1F5CF	🗏
U+1F5D0	🗐
U+1F5D1	🗑
U+1F5D2	🗒
U+1F5D3	🗓
U+1F5D4	🗔
U+1F5D5	🗕
U+1F5D6	🗖
U+1F5D7	🗗
U+1F5D8	🗘
U+1F5D9	🗙
U+1F5DA	🗚
U+1F5DB	🗛
U+1F5DC	🗜
U+1F5DD	🗝
U+1F5DE	🗞
U+1F5DF	🗟
U+1F5E0	🗠
U+1F5E1	🗡
U+1F5E2	🗢
U+1F5E3	🗣
U+1F5E4	🗤
U+1F5E5	🗥
U+1F5E6	🗦
U+1F5E7	🗧
U+1F5E8	🗨
U+1F5E9	🗩
U+1F5EA	🗪
U+1F5EB	🗫
U+1F5EC	🗬
U+1F5ED	🗭
U+1F5EE	🗮
U+1F5EF	🗯
U+1F5F0	🗰
U+1F5F1	🗱
U+1F5F2	🗲
U+1F5F3	🗳
U+1F5F4	🗴
U+1F5F5	🗵
U+1F5F6	🗶
U+1F5F7	🗷
U+1F5F8	🗸
U+1F5F9	🗹
U+1F5FA	🗺
U+1F5FB	🗻
U+1F5FC	🗼
U+1F5FD	🗽
U+1F5FE	🗾
U+1F5FF	🗿
U+1F600	😀
U+1F601	😁
U+1F602	😂
U+1F603	😃
U+1F604	😄
U+1F605	😅
U+1F606	😆
U+1F607	😇
U+1F608	😈
U+1F609	😉
U+1F60A	😊
U+1F60B	😋
U+1F60C	😌
U+1F60D	😍
U+1F60E	😎
U+1F60F	😏
U+1F610	😐
U+1F611	😑
U+1F612	😒
U+1F613	😓
U+1F614	😔
U+1F615	😕
U+1F616	😖
U+1F617	😗
U+1F618	😘
U+1F619	😙
U+1F61A	😚
U+1F61B	😛
U+1F61C	😜
U+1F61D	😝
U+1F61E	😞
U+1F61F	😟
U+1F620	😠
U+1F621	😡
U+1F622	😢
U+1F623	😣
U+1F624	😤
U+1F625	😥
U+1F626	😦
U+1F627	😧
U+1F628	😨
U+1F629	😩
U+1F62A	😪
U+1F62B	😫
U+1F62C	😬
U+1F62D	😭
U+1F62E	😮
U+1F62F	😯
U+1F630	😰
U+1F631	😱
U+1F632	😲
U+1F633	😳
U+1F634	😴
U+1F635	😵
U+1F636	😶
U+1F637	😷
U+1F638	😸
U+1F639	😹
U+1F63A	😺
U+1F63B	😻
U+1F63C	😼
U+1F63D	😽
U+1F63E	😾
U+1F63F	😿
U+1F640	🙀
U+1F641	🙁
U+1F642	🙂
U+1F643	🙃
U+1F644	🙄
U+1F645	🙅
U+1F646	🙆
U+1F647	🙇
U+1F648	🙈
U+1F649	🙉
U+1F64A	🙊
U+1F64B	🙋
U+1F64C	🙌
U+1F64D	🙍
U+1F64E	🙎
U+1F64F	🙏
U+1F650	🙐
U+1F651	🙑
U+1F652	🙒
U+1F653	🙓
U+1F654	🙔
U+1F655	🙕
U+1F656	🙖
U+1F657	🙗
U+1F658	🙘
U+1F659	🙙
U+1F65A	🙚
U+1F65B	🙛
U+1F65C	🙜
U+1F65D	🙝
U+1F65E	🙞
U+1F65F	🙟
U+1F660	🙠
U+1F661	🙡
U+1F662	🙢
U+1F663	🙣
U+1F664	🙤
U+1F665	🙥
U+1F666	🙦
U+1F667	🙧
U+1F668	🙨
U+1F669	🙩
U+1F66A	🙪
U+1F66B	🙫
U+1F66C	🙬
U+1F66D	🙭
U+1F66E	🙮
U+1F66F	🙯
U+1F670	🙰
U+1F671	🙱
U+1F672	🙲
U+1F673	🙳
U+1F674	🙴
U+1F675	🙵
U+1F676	🙶
U+1F677	🙷
U+1F678	🙸
U+1F679	🙹
U+1F67A	🙺
U+1F67B	🙻
U+1F67C	🙼
U+1F67D	🙽
U+1F67E	🙾
U+1F67F	🙿
U+1F680	🚀
U+1F681	🚁
U+1F682	🚂
U+1F683	🚃
U+1F684	🚄
U+1F685	🚅
U+1F686	🚆
U+1F687	🚇
U+1F688	🚈
U+1F689	🚉
U+1F68A	🚊
U+1F68B	🚋
U+1F68C	🚌
U+1F68D	🚍
U+1F68E	🚎
U+1F68F	🚏
U+1F690	🚐
U+1F691	🚑
U+1F692	🚒
U+1F693	🚓
U+1F694	🚔
U+1F695	🚕
U+1F696	🚖
U+1F697	🚗
U+1F698	🚘
U+1F699	🚙
U+1F69A	🚚
U+1F69B	🚛
U+1F69C	🚜
U+1F69D	🚝
U+1F69E	🚞
U+1F69F	🚟
U+1F6A0	🚠
U+1F6A1	🚡
U+1F6A2	🚢
U+1F6A3	🚣
U+1F6A4	🚤
U+1F6A5	🚥
U+1F6A6	🚦
U+1F6A7	🚧
U+1F6A8	🚨
U+1F6A9	🚩
U+1F6AA	🚪
U+1F6AB	🚫
U+1F6AC	🚬
U+1F6AD	🚭
U+1F6AE	🚮
U+1F6AF	🚯
U+1F6B0	🚰
U+1F6B1	🚱
U+1F6B2	🚲
U+1F6B3	🚳
U+1F6B4	🚴
U+1F6B5	🚵
U+1F6B6	🚶
U+1F6B7	🚷
U+1F6B8	🚸
U+1F6B9	🚹
U+1F6BA	🚺
U+1F6BB	🚻
U+1F6BC	🚼
U+1F6BD	🚽
U+1F6BE	🚾
U+1F6BF	🚿
U+1F6C0	🛀
U+1F6C1	🛁
U+1F6C2	🛂
U+1F6C3	🛃
U+1F6C4	🛄
U+1F6C5	🛅
U+1F6C6	🛆
U+1F6C7	🛇
U+1F6C8	🛈
U+1F6C9	🛉
U+1F6CA	🛊
U+1F6CB	🛋
U+1F6CC	🛌
U+1F6CD	🛍
U+1F6CE	🛎
U+1F6CF	🛏
U+1F6D0	🛐
U+1F6D1	🛑
U+1F6D2	🛒
U+1F6D3	🛓
U+1F6D4	🛔
U+1F6D5	🛕
U+1F6D6	🛖
U+1F6D7	🛗
U+1F6DC	🛜
U+1F6DD	🛝
U+1F6DE	🛞
U+1F6DF	🛟
U+1F6E0	🛠
U+1F6E1	🛡
U+1F6E2	🛢
U+1F6E3	🛣
U+1F6E4	🛤
U+1F6E5	🛥
U+1F6E6	🛦
U+1F6E7	🛧
U+1F6E8	🛨
U+1F6E9	🛩
U+1F6EA	🛪
U+1F6EB	🛫
U+1F6EC	🛬
U+1F6F0	🛰
U+1F6F1	🛱
U+1F6F2	🛲
U+1F6F3	🛳
U+1F6F4	🛴
U+1F6F5	🛵
U+1F6F6	🛶
U+1F6F7	🛷
U+1F6F8	🛸
U+1F6F9	🛹
U+1F6FA	🛺
U+1F6FB	🛻
U+1F6FC	🛼
U+1F700	🜀
U+1F701	🜁
U+1F702	🜂
U+1F703	🜃
U+1F704	🜄
U+1F705	🜅
U+1F706	🜆
U+1F707	🜇
U+1F708	🜈
U+1F709	🜉
U+1F70A	🜊
U+1F70B	🜋
U+1F70C	🜌
U+1F70D	🜍
U+1F70E	🜎
U+1F70F	🜏
U+1F710	🜐
U+1F711	🜑
U+1F712	🜒
U+1F713	🜓
U+1F714	🜔
U+1F715	🜕
U+1F716	🜖
U+1F717	🜗
U+1F718	🜘
U+1F719	🜙
U+1F71A	🜚
U+1F71B	🜛
U+1F71C	🜜
U+1F71D	🜝
U+1F71E	🜞
U+1F71F	🜟
U+1F720	🜠
U+1F721	🜡
U+1F722	🜢
U+1F723	🜣
U+1F724	🜤
U+1F725	🜥
U+1F726	🜦
U+1F727	🜧
U+1F728	🜨
U+1F729	🜩
U+1F72A	🜪
U+1F72B	🜫
U+1F72C	🜬
U+1F72D	🜭
U+1F72E	🜮
U+1F72F	🜯
U+1F730	🜰
U+1F731	🜱
U+1F732	🜲
U+1F733	🜳
U+1F734	🜴
U+1F735	🜵
U+1F736	🜶
U+1F737	🜷
U+1F738	🜸
U+1F739	🜹
U+1F73A	🜺
U+1F73B	🜻
U+1F73C	🜼
U+1F73D	🜽
U+1F73E	🜾
U+1F73F	🜿
U+1F740	🝀
U+1F741	🝁
U+1F742	🝂
U+1F743	🝃
U+1F744	🝄
U+1F745	🝅
U+1F746	🝆
U+1F747	🝇
U+1F748	🝈
U+1F749	🝉
U+1F74A	🝊
U+1F74B	🝋
U+1F74C	🝌
U+1F74D	🝍
U+1F74E	🝎
U+1F74F	🝏
U+1F750	🝐
U+1F751	🝑
U+1F752	🝒
U+1F753	🝓
U+1F754	🝔
U+1F755	🝕
U+1F756	🝖
U+1F757	🝗
U+1F758	🝘
U+1F759	🝙
U+1F75A	🝚
U+1F75B	🝛
U+1F75C	🝜
U+1F75D	🝝
U+1F75E	🝞
U+1F75F	🝟
U+1F760	🝠
U+1F761	🝡
U+1F762	🝢
U+1F763	🝣
U+1F764	🝤
U+1F765	🝥
U+1F766	🝦
U+1F767	🝧
U+1F768	🝨
U+1F769	🝩
U+1F76A	🝪
U+1F76B	🝫
U+1F76C	🝬
U+1F76D	🝭
U+1F76E	🝮
U+1F76F	🝯
U+1F770	🝰
U+1F771	🝱
U+1F772	🝲
U+1F773	🝳
U+1F774	🝴
U+1F775	🝵
U+1F776	🝶
U+1F77B	🝻
U+1F77C	🝼
U+1F77D	🝽
U+1F77E	🝾
U+1F77F	🝿
U+1F780	🞀
U+1F781	🞁
U+1F782	🞂
U+1F783	🞃
U+1F784	🞄
U+1F785	🞅
U+1F786	🞆
U+1F787	🞇
U+1F788	🞈
U+1F789	🞉
U+1F78A	🞊
U+1F78B	🞋
U+1F78C	🞌
U+1F78D	🞍
U+1F78E	🞎
U+1F78F	🞏
U+1F790	🞐
U+1F791	🞑
U+1F792	🞒
U+1F793	🞓
U+1F794	🞔
U+1F795	🞕
U+1F796	🞖
U+1F797	🞗
U+1F798	🞘
U+1F799	🞙
U+1F79A	🞚
U+1F79B	🞛
U+1F79C	🞜
U+1F79D	🞝
U+1F79E	🞞
U+1F79F	🞟
U+1F7A0	🞠
U+1F7A1	🞡
U+1F7A2	🞢
U+1F7A3	🞣
U+1F7A4	🞤
U+1F7A5	🞥
U+1F7A6	🞦
U+1F7A7	🞧
U+1F7A8	🞨
U+1F7A9	🞩
U+1F7AA	🞪
U+1F7AB	🞫
U+1F7AC	🞬
U+1F7AD	🞭
U+1F7AE	🞮
U+1F7AF	🞯
U+1F7B0	🞰
U+1F7B1	🞱
U+1F7B2	🞲
U+1F7B3	🞳
U+1F7B4	🞴
U+1F7B5	🞵
U+1F7B6	🞶
U+1F7B7	🞷
U+1F7B8	🞸
U+1F7B9	🞹
U+1F7BA	🞺
U+1F7BB	🞻
U+1F7BC	🞼
U+1F7BD	🞽
U+1F7BE	🞾
U+1F7BF	🞿
U+1F7C0	🟀
U+1F7C1	🟁
U+1F7C2	🟂
U+1F7C3	🟃
U+1F7C4	🟄
U+1F7C5	🟅
U+1F7C6	🟆
U+1F7C7	🟇
U+1F7C8	🟈
U+1F7C9	🟉
U+1F7CA	🟊
U+1F7CB	🟋
U+1F7CC	🟌
U+1F7CD	🟍
U+1F7CE	🟎
U+1F7CF	🟏
U+1F7D0	🟐
U+1F7D1	🟑
U+1F7D2	🟒
U+1F7D3	🟓
U+1F7D4	🟔
U+1F7D5	🟕
U+1F7D6	🟖
U+1F7D7	🟗
U+1F7D8	🟘
U+1F7D9	🟙
U+1F7E0	🟠
U+1F7E1	🟡
U+1F7E2	🟢
U+1F7E3	🟣
U+1F7E4	🟤
U+1F7E5	🟥
U+1F7E6	🟦
U+1F7E7	🟧
U+1F7E8	🟨
U+1F7E9	🟩
U+1F7EA	🟪
U+1F7EB	🟫
U+1F7F0	🟰
U+1F800	🠀
U+1F801	🠁
U+1F802	🠂
U+1F803	🠃
U+1F804	🠄
U+1F805	🠅
U+1F806	🠆
U+1F807	🠇
U+1F808	🠈
U+1F809	🠉
U+1F80A	🠊
U+1F80B	🠋
U+1F810	🠐
U+1F811	🠑
U+1F812	🠒
U+1F813	🠓
U+1F814	🠔
U+1F815	🠕
U+1F816	🠖
U+1F817	🠗
U+1F818	🠘
U+1F819	🠙
U+1F81A	🠚
U+1F81B	🠛
U+1F81C	🠜
U+1F81D	🠝
U+1F81E	🠞
U+1F81F	🠟
U+1F820	🠠
U+1F821	🠡
U+1F822	🠢
U+1F823	🠣
U+1F824	🠤
U+1F825	🠥
U+1F826	🠦
U+1F827	🠧
U+1F828	🠨
U+1F829	🠩
U+1F82A	🠪
U+1F82B	🠫
U+1F82C	🠬
U+1F82D	🠭
U+1F82E	🠮
U+1F82F	🠯
U+1F830	🠰
U+1F831	🠱
U+1F832	🠲
U+1F833	🠳
U+1F834	🠴
U+1F835	🠵
U+1F836	🠶
U+1F837	🠷
U+1F838	🠸
U+1F839	🠹
U+1F83A	🠺
U+1F83B	🠻
U+1F83C	🠼
U+1F83D	🠽
U+1F83E	🠾
U+1F83F	🠿
U+1F840	🡀
U+1F841	🡁
U+1F842	🡂
U+1F843	🡃
U+1F844	🡄
U+1F845	🡅
U+1F846	🡆
U+1F847	🡇
U+1F850	🡐
U+1F851	🡑
U+1F852	🡒
U+1F853	🡓
U+1F854	🡔
U+1F855	🡕
U+1F856	🡖
U+1F857	🡗
U+1F858	🡘
U+1F859	🡙
U+1F860	🡠
U+1F861	🡡
U+1F862	🡢
U+1F863	🡣
U+1F864	🡤
U+1F865	🡥
U+1F866	🡦
U+1F867	🡧
U+1F868	🡨
U+1F869	🡩
U+1F86A	🡪
U+1F86B	🡫
U+1F86C	🡬
U+1F86D	🡭
U+1F86E	🡮
U+1F86F	🡯
U+1F870	🡰
U+1F871	🡱
U+1F872	🡲
U+1F873	🡳
U+1F874	🡴
U+1F875	🡵
U+1F876	🡶
U+1F877	🡷
U+1F878	🡸
U+1F879	🡹
U+1F87A	🡺
U+1F87B	🡻
U+1F87C	🡼
U+1F87D	🡽
U+1F87E	🡾
U+1F87F	🡿
U+1F880	🢀
U+1F881	🢁
U+1F882	🢂
U+1F883	🢃
U+1F884	🢄
U+1F885	🢅
U+1F886	🢆
U+1F887	🢇
U+1F890	🢐
U+1F891	🢑
U+1F892	🢒
U+1F893	🢓
U+1F894	🢔
U+1F895	🢕
U+1F896	🢖
U+1F897	🢗
U+1F898	🢘
U+1F899	🢙
U+1F89A	🢚
U+1F89B	🢛
U+1F89C	🢜
U+1F89D	🢝
U+1F89E	🢞
U+1F89F	🢟
U+1F8A0	🢠
U+1F8A1	🢡
U+1F8A2	🢢
U+1F8A3	🢣
U+1F8A4	🢤
U+1F8A5	🢥
U+1F8A6	🢦
U+1F8A7	🢧
U+1F8A8	🢨
U+1F8A9	🢩
U+1F8AA	🢪
U+1F8AB	🢫
U+1F8AC	🢬
U+1F8AD	🢭
U+1F8B0	🢰
U+1F8B1	🢱
U+1F900	🤀
U+1F901	🤁
U+1F902	🤂
U+1F903	🤃
U+1F904	🤄
U+1F905	🤅
U+1F906	🤆
U+1F907	🤇
U+1F908	🤈
U+1F909	🤉
U+1F90A	🤊
U+1F90B	🤋
U+1F90C	🤌
U+1F90D	🤍
U+1F90E	🤎
U+1F90F	🤏
U+1F910	🤐
U+1F911	🤑
U+1F912	🤒
U+1F913	🤓
U+1F914	🤔
U+1F915	🤕
U+1F916	🤖
U+1F917	🤗
U+1F918	🤘
U+1F919	🤙
U+1F91A	🤚
U+1F91B	🤛
U+1F91C	🤜
U+1F91D	🤝
U+1F91E	🤞
U+1F91F	🤟
U+1F920	🤠
U+1F921	🤡
U+1F922	🤢
U+1F923	🤣
U+1F924	🤤
U+1F925	🤥
U+1F926	🤦
U+1F927	🤧
U+1F928	🤨
U+1F929	🤩
U+1F92A	🤪
U+1F92B	🤫
U+1F92C	🤬
U+1F92D	🤭
U+1F92E	🤮
U+1F92F	🤯
U+1F930	🤰
U+1F931	🤱
U+1F932	🤲
U+1F933	🤳
U+1F934	🤴
U+1F935	🤵
U+1F936	🤶
U+1F937	🤷
U+1F938	🤸
U+1F939	🤹
U+1F93A	🤺
U+1F93B	🤻
U+1F93C	🤼
U+1F93D	🤽
U+1F93E	🤾
U+1F93F	🤿
U+1F940	🥀
U+1F941	🥁
U+1F942	🥂
U+1F943	🥃
U+1F944	🥄
U+1F945	🥅
U+1F946	🥆
U+1F947	🥇
U+1F948	🥈
U+1F949	🥉
U+1F94A	🥊
U+1F94B	🥋
U+1F94C	🥌
U+1F94D	🥍
U+1F94E	🥎
U+1F94F	🥏
U+1F950	🥐
U+1F951	🥑
U+1F952	🥒
U+1F953	🥓
U+1F954	🥔
U+1F955	🥕
U+1F956	🥖
U+1F957	🥗
U+1F958	🥘
U+1F959	🥙
U+1F95A	🥚
U+1F95B	🥛
U+1F95C	🥜
U+1F95D	🥝
U+1F95E	🥞
U+1F95F	🥟
U+1F960	🥠
U+1F961	🥡
U+1F962	🥢
U+1F963	🥣
U+1F964	🥤
U+1F965	🥥
U+1F966	🥦
U+1F967	🥧
U+1F968	🥨
U+1F969	🥩
U+1F96A	🥪
U+1F96B	🥫
U+1F96C	🥬
U+1F96D	🥭
U+1F96E	🥮
U+1F96F	🥯
U+1F970	🥰
U+1F971	🥱
U+1F972	🥲
U+1F973	🥳
U+1F974	🥴
U+1F975	🥵
U+1F976	🥶
U+1F977	🥷
U+1F978	🥸
U+1F979	🥹
U+1F97A	🥺
U+1F97B	🥻
U+1F97C	🥼
U+1F97D	🥽
U+1F97E	🥾
U+1F97F	🥿
U+1F980	🦀
U+1F981	🦁
U+1F982	🦂
U+1F983	🦃
U+1F984	🦄
U+1F985	🦅
U+1F986	🦆
U+1F987	🦇
U+1F988	🦈
U+1F989	🦉
U+1F98A	🦊
U+1F98B	🦋
U+1F98C	🦌
U+1F98D	🦍
U+1F98E	🦎
U+1F98F	🦏
U+1F990	🦐
U+1F991	🦑
U+1F992	🦒
U+1F993	🦓
U+1F994	🦔
U+1F995	🦕
U+1F996	🦖
U+1F997	🦗
U+1F998	🦘
U+1F999	🦙
U+1F99A	🦚
U+1F99B	🦛
U+1F99C	🦜
U+1F99D	🦝
U+1F99E	🦞
U+1F99F	🦟
U+1F9A0	🦠
U+1F9A1	🦡
U+1F9A2	🦢
U+1F9A3	🦣
U+1F9A4	🦤
U+1F9A5	🦥
U+1F9A6	🦦
U+1F9A7	🦧
U+1F9A8	🦨
U+1F9A9	🦩
U+1F9AA	🦪
U+1F9AB	🦫
U+1F9AC	🦬
U+1F9AD	🦭
U+1F9AE	🦮
U+1F9AF	🦯
U+1F9B0	🦰
U+1F9B1	🦱
U+1F9B2	🦲
U+1F9B3	🦳
U+1F9B4	🦴
U+1F9B5	🦵
U+1F9B6	🦶
U+1F9B7	🦷
U+1F9B8	🦸
U+1F9B9	🦹
U+1F9BA	🦺
U+1F9BB	🦻
U+1F9BC	🦼
U+1F9BD	🦽
U+1F9BE	🦾
U+1F9BF	🦿
U+1F9C0	🧀
U+1F9C1	🧁
U+1F9C2	🧂
U+1F9C3	🧃
U+1F9C4	🧄
U+1F9C5	🧅
U+1F9C6	🧆
U+1F9C7	🧇
U+1F9C8	🧈
U+1F9C9	🧉
U+1F9CA	🧊
U+1F9CB	🧋
U+1F9CC	🧌
U+1F9CD	🧍
U+1F9CE	🧎
U+1F9CF	🧏
U+1F9D0	🧐
U+1F9D1	🧑
U+1F9D2	🧒
U+1F9D3	🧓
U+1F9D4	🧔
U+1F9D5	🧕
U+1F9D6	🧖
U+1F9D7	🧗
U+1F9D8	🧘
U+1F9D9	🧙
U+1F9DA	🧚
U+1F9DB	🧛
U+1F9DC	🧜
U+1F9DD	🧝
U+1F9DE	🧞
U+1F9DF	🧟
U+1F9E0	🧠
U+1F9E1	🧡
U+1F9E2	🧢
U+1F9E3	🧣
U+1F9E4	🧤
U+1F9E5	🧥
U+1F9E6	🧦
U+1F9E7	🧧
U+1F9E8	🧨
U+1F9E9	🧩
U+1F9EA	🧪
U+1F9EB	🧫
U+1F9EC	🧬
U+1F9ED	🧭
U+1F9EE	🧮
U+1F9EF	🧯
U+1F9F0	🧰
U+1F9F1	🧱
U+1F9F2	🧲
U+1F9F3	🧳
U+1F9F4	🧴
U+1F9F5	🧵
U+1F9F6	🧶
U+1F9F7	🧷
U+1F9F8	🧸
U+1F9F9	🧹
U+1F9FA	🧺
U+1F9FB	🧻
U+1F9FC	🧼
U+1F9FD	🧽
U+1F9FE	🧾
U+1F9FF	🧿
U+1FA00	🨀
U+1FA01	🨁
U+1FA02	🨂
U+1FA03	🨃
U+1FA04	🨄
U+1FA05	🨅
U+1FA06	🨆
U+1FA07	🨇
U+1FA08	🨈
U+1FA09	🨉
U+1FA0A	🨊
U+1FA0B	🨋
U+1FA0C	🨌
U+1FA0D	🨍
U+1FA0E	🨎
U+1FA0F	🨏
U+1FA10	🨐
U+1FA11	🨑
U+1FA12	🨒
U+1FA13	🨓
U+1FA14	🨔
U+1FA15	🨕
U+1FA16	🨖
U+1FA17	🨗
U+1FA18	🨘
U+1FA19	🨙
U+1FA1A	🨚
U+1FA1B	🨛
U+1FA1C	🨜
U+1FA1D	🨝
U+1FA1E	🨞
U+1FA1F	🨟
U+1FA20	🨠
U+1FA21	🨡
U+1FA22	🨢
U+1FA23	🨣
U+1FA24	🨤
U+1FA25	🨥
U+1FA26	🨦
U+1FA27	🨧
U+1FA28	🨨
U+1FA29	🨩
U+1FA2A	🨪
U+1FA2B	🨫
U+1FA2C	🨬
U+1FA2D	🨭
U+1FA2E	🨮
U+1FA2F	🨯
U+1FA30	🨰
U+1FA31	🨱
U+1FA32	🨲
U+1FA33	🨳
U+1FA34	🨴
U+1FA35	🨵
U+1FA36	🨶
U+1FA37	🨷
U+1FA38	🨸
U+1FA39	🨹
U+1FA3A	🨺
U+1FA3B	🨻
U+1FA3C	🨼
U+1FA3D	🨽
U+1FA3E	🨾
U+1FA3F	🨿
U+1FA40	🩀
U+1FA41	🩁
U+1FA42	🩂
U+1FA43	🩃
U+1FA44	🩄
U+1FA45	🩅
U+1FA46	🩆
U+1FA47	🩇
U+1FA48	🩈
U+1FA49	🩉
U+1FA4A	🩊
U+1FA4B	🩋
U+1FA4C	🩌
U+1FA4D	🩍
U+1FA4E	🩎
U+1FA4F	🩏
U+1FA50	🩐
U+1FA51	🩑
U+1FA52	🩒
U+1FA53	🩓
U+1FA60	🩠
U+1FA61	🩡
U+1FA62	🩢
U+1FA63	🩣
U+1FA64	🩤
U+1FA65	🩥
U+1FA66	🩦
U+1FA67	🩧
U+1FA68	🩨
U+1FA69	🩩
U+1FA6A	🩪
U+1FA6B	🩫
U+1FA6C	🩬
U+1FA6D	🩭
U+1FA70	🩰
U+1FA71	🩱
U+1FA72	🩲
U+1FA73	🩳
U+1FA74	🩴
U+1FA75	🩵
U+1FA76	🩶
U+1FA77	🩷
U+1FA78	🩸
U+1FA79	🩹
U+1FA7A	🩺
U+1FA7B	🩻
U+1FA7C	🩼
U+1FA80	🪀
U+1FA81	🪁
U+1FA82	🪂
U+1FA83	🪃
U+1FA84	🪄
U+1FA85	🪅
U+1FA86	🪆
U+1FA87	🪇
U+1FA88	🪈
U+1FA90	🪐
U+1FA91	🪑
U+1FA92	🪒
U+1FA93	🪓
U+1FA94	🪔
U+1FA95	🪕
U+1FA96	🪖
U+1FA97	🪗
U+1FA98	🪘
U+1FA99	🪙
U+1FA9A	🪚
U+1FA9B	🪛
U+1FA9C	🪜
U+1FA9D	🪝
U+1FA9E	🪞
U+1FA9F	🪟
U+1FAA0	🪠
U+1FAA1	🪡
U+1FAA2	🪢
U+1FAA3	🪣
U+1FAA4	🪤
U+1FAA5	🪥
U+1FAA6	🪦
U+1FAA7	🪧
U+1FAA8	🪨
U+1FAA9	🪩
U+1FAAA	🪪
U+1FAAB	🪫
U+1FAAC	🪬
U+1FAAD	🪭
U+1FAAE	🪮
U+1FAAF	🪯
U+1FAB0	🪰
U+1FAB1	🪱
U+1FAB2	🪲
U+1FAB3	🪳
U+1FAB4	🪴
U+1FAB5	🪵
U+1FAB6	🪶
U+1FAB7	🪷
U+1FAB8	🪸
U+1FAB9	🪹
U+1FABA	🪺
U+1FABB	🪻
U+1FABC	🪼
U+1FABD	🪽
U+1FABF	🪿
U+1FAC0	🫀
U+1FAC1	🫁
U+1FAC2	🫂
U+1FAC3	🫃
U+1FAC4	🫄
U+1FAC5	🫅
U+1FACE	🫎
U+1FACF	🫏
U+1FAD0	🫐
U+1FAD1	🫑
U+1FAD2	🫒
U+1FAD3	🫓
U+1FAD4	🫔
U+1FAD5	🫕
U+1FAD6	🫖
U+1FAD7	🫗
U+1FAD8	🫘
U+1FAD9	🫙
U+1FADA	🫚
U+1FADB	🫛
U+1FAE0	🫠
U+1FAE1	🫡
U+1FAE2	🫢
U+1FAE3	🫣
U+1FAE4	🫤
U+1FAE5	🫥
U+1FAE6	🫦
U+1FAE7	🫧
U+1FAE8	🫨
U+1FAF0	🫰
U+1FAF1	🫱
U+1FAF2	🫲
U+1FAF3	🫳
U+1FAF4	🫴
U+1FAF5	🫵
U+1FAF6	🫶
U+1FAF7	🫷
U+1FAF8	🫸
```

### Symbols / Manual — manually curated typographic symbols (74 source entries; source: `_UNICODE_SYMBOLS`)

```text
©
®
™
€
£
¥
$
§
¶
•
…
—
–
·
×
÷
±
°
µ
∞
≠
≤
≥
≈
√
π
Ω
Δ
✓
✔
✕
✗
★
☆
♥
♡
♦
♣
♠
♪
♫
→
←
↑
↓
↔
⇒
⇧
⌘
⌥
⚠
☢
☣
☯
☮
✈
✉
☕
※
〒
々
・
「
」
『
』
【
】
✓✓
★★
♥♥
♡♡
→→
!!!
```

### Symbols / Unicode Code Points — symbols from the frozen Unicode set (1,200 code points; source: `SYMBOL_CODEPOINTS`)

```text
U+00A1	¡
U+2010	‐
U+207A	⁺
U+20A0	₠
U+2100	℀
U+218A	↊
U+2190	←
U+2200	∀
U+2300	⌀
U+2400	␀
U+249C	⒜
U+2500	─
U+2580	▀
U+25A0	■
U+2600	☀
U+2700	✀
U+27C0	⟀
U+27F0	⟰
U+2800	⠀
U+2900	⤀
U+2980	⦀
U+2A00	⨀
U+2B00	⬀
U+00A2	¢
U+2011	‑
U+207B	⁻
U+20A1	₡
U+2101	℁
U+218B	↋
U+2191	↑
U+2201	∁
U+2301	⌁
U+2401	␁
U+249D	⒝
U+2501	━
U+2581	▁
U+25A1	□
U+2601	☁
U+2701	✁
U+27C1	⟁
U+27F1	⟱
U+2801	⠁
U+2901	⤁
U+2981	⦁
U+2A01	⨁
U+2B01	⬁
U+00A3	£
U+2012	‒
U+207C	⁼
U+20A2	₢
U+2103	℃
U+2192	→
U+2202	∂
U+2302	⌂
U+2402	␂
U+249E	⒞
U+2502	│
U+2582	▂
U+25A2	▢
U+2602	☂
U+2702	✂
U+27C2	⟂
U+27F2	⟲
U+2802	⠂
U+2902	⤂
U+2982	⦂
U+2A02	⨂
U+2B02	⬂
U+00A4	¤
U+2013	–
U+207D	⁽
U+20A3	₣
U+2104	℄
U+2193	↓
U+2203	∃
U+2303	⌃
U+2403	␃
U+249F	⒟
U+2503	┃
U+2583	▃
U+25A3	▣
U+2603	☃
U+2703	✃
U+27C3	⟃
U+27F3	⟳
U+2803	⠃
U+2903	⤃
U+2983	⦃
U+2A03	⨃
U+2B03	⬃
U+00A5	¥
U+2014	—
U+207E	⁾
U+20A4	₤
U+2105	℅
U+2194	↔
U+2204	∄
U+2304	⌄
U+2404	␄
U+24A0	⒠
U+2504	┄
U+2584	▄
U+25A4	▤
U+2604	☄
U+2704	✄
U+27C4	⟄
U+27F4	⟴
U+2804	⠄
U+2904	⤄
U+2984	⦄
U+2A04	⨄
U+2B04	⬄
U+00A6	¦
U+2015	―
U+208A	₊
U+20A5	₥
U+2106	℆
U+2195	↕
U+2205	∅
U+2305	⌅
U+2405	␅
U+24A1	⒡
U+2505	┅
U+2585	▅
U+25A5	▥
U+2605	★
U+2705	✅
U+27C5	⟅
U+27F5	⟵
U+2805	⠅
U+2905	⤅
U+2985	⦅
U+2A05	⨅
U+2B05	⬅
U+00A7	§
U+2016	‖
U+208B	₋
U+20A6	₦
U+2108	℈
U+2196	↖
U+2206	∆
U+2306	⌆
U+2406	␆
U+24A2	⒢
U+2506	┆
U+2586	▆
U+25A6	▦
U+2606	☆
U+2706	✆
U+27C6	⟆
U+27F6	⟶
U+2806	⠆
U+2906	⤆
U+2986	⦆
U+2A06	⨆
U+2B06	⬆
U+00A8	¨
U+2017	‗
U+208C	₌
U+20A7	₧
U+2109	℉
U+2197	↗
U+2207	∇
U+2307	⌇
U+2407	␇
U+24A3	⒣
U+2507	┇
U+2587	▇
U+25A7	▧
U+2607	☇
U+2707	✇
U+27C7	⟇
U+27F7	⟷
U+2807	⠇
U+2907	⤇
U+2987	⦇
U+2A07	⨇
U+2B07	⬇
U+00A9	©
U+2018	‘
U+208D	₍
U+20A8	₨
U+2114	℔
U+2198	↘
U+2208	∈
U+2308	⌈
U+2408	␈
U+24A4	⒤
U+2508	┈
U+2588	█
U+25A8	▨
U+2608	☈
U+2708	✈
U+27C8	⟈
U+27F8	⟸
U+2808	⠈
U+2908	⤈
U+2988	⦈
U+2A08	⨈
U+2B08	⬈
U+00AB	«
U+2019	’
U+208E	₎
U+20A9	₩
U+2116	№
U+2199	↙
U+2209	∉
U+2309	⌉
U+2409	␉
U+24A5	⒥
U+2509	┉
U+2589	▉
U+25A9	▩
U+2609	☉
U+2709	✉
U+27C9	⟉
U+27F9	⟹
U+2809	⠉
U+2909	⤉
U+2989	⦉
U+2A09	⨉
U+2B09	⬉
U+00AC	¬
U+201A	‚
U+20AA	₪
U+2117	℗
U+219A	↚
U+220A	∊
U+230A	⌊
U+240A	␊
U+24A6	⒦
U+250A	┊
U+258A	▊
U+25AA	▪
U+260A	☊
U+270A	✊
U+27CA	⟊
U+27FA	⟺
U+280A	⠊
U+290A	⤊
U+298A	⦊
U+2A0A	⨊
U+2B0A	⬊
U+00AE	®
U+201B	‛
U+20AB	₫
U+2118	℘
U+219B	↛
U+220B	∋
U+230B	⌋
U+240B	␋
U+24A7	⒧
U+250B	┋
U+258B	▋
U+25AB	▫
U+260B	☋
U+270B	✋
U+27CB	⟋
U+27FB	⟻
U+280B	⠋
U+290B	⤋
U+298B	⦋
U+2A0B	⨋
U+2B0B	⬋
U+00AF	¯
U+201C	“
U+20AC	€
U+211E	℞
U+219C	↜
U+220C	∌
U+230C	⌌
U+240C	␌
U+24A8	⒨
U+250C	┌
U+258C	▌
U+25AC	▬
U+260C	☌
U+270C	✌
U+27CC	⟌
U+27FC	⟼
U+280C	⠌
U+290C	⤌
U+298C	⦌
U+2A0C	⨌
U+2B0C	⬌
U+00B0	°
U+201D	”
U+20AD	₭
U+211F	℟
U+219D	↝
U+220D	∍
U+230D	⌍
U+240D	␍
U+24A9	⒩
U+250D	┍
U+258D	▍
U+25AD	▭
U+260D	☍
U+270D	✍
U+27CD	⟍
U+27FD	⟽
U+280D	⠍
U+290D	⤍
U+298D	⦍
U+2A0D	⨍
U+2B0D	⬍
U+00B1	±
U+201E	„
U+20AE	₮
U+2120	℠
U+219E	↞
U+220E	∎
U+230E	⌎
U+240E	␎
U+24AA	⒪
U+250E	┎
U+258E	▎
U+25AE	▮
U+260E	☎
U+270E	✎
U+27CE	⟎
U+27FE	⟾
U+280E	⠎
U+290E	⤎
U+298E	⦎
U+2A0E	⨎
U+2B0E	⬎
U+00B4	´
U+201F	‟
U+20AF	₯
U+2121	℡
U+219F	↟
U+220F	∏
U+230F	⌏
U+240F	␏
U+24AB	⒫
U+250F	┏
U+258F	▏
U+25AF	▯
U+260F	☏
U+270F	✏
U+27CF	⟏
U+27FF	⟿
U+280F	⠏
U+290F	⤏
U+298F	⦏
U+2A0F	⨏
U+2B0F	⬏
U+00B6	¶
U+2020	†
U+20B0	₰
U+2122	™
U+21A0	↠
U+2210	∐
U+2310	⌐
U+2410	␐
U+24AC	⒬
U+2510	┐
U+2590	▐
U+25B0	▰
U+2610	☐
U+2710	✐
U+27D0	⟐
U+2810	⠐
U+2910	⤐
U+2990	⦐
U+2A10	⨐
U+2B10	⬐
U+00B7	·
U+2021	‡
U+20B1	₱
U+2123	℣
U+21A1	↡
U+2211	∑
U+2311	⌑
U+2411	␑
U+24AD	⒭
U+2511	┑
U+2591	░
U+25B1	▱
U+2611	☑
U+2711	✑
U+27D1	⟑
U+2811	⠑
U+2911	⤑
U+2991	⦑
U+2A11	⨑
U+2B11	⬑
U+00B8	¸
U+2022	•
U+20B2	₲
U+2125	℥
U+21A2	↢
U+2212	−
U+2312	⌒
U+2412	␒
U+24AE	⒮
U+2512	┒
U+2592	▒
U+25B2	▲
U+2612	☒
U+2712	✒
U+27D2	⟒
U+2812	⠒
U+2912	⤒
U+2992	⦒
U+2A12	⨒
U+2B12	⬒
U+00BB	»
U+2023	‣
U+20B3	₳
U+2127	℧
U+21A3	↣
U+2213	∓
U+2313	⌓
U+2413	␓
U+24AF	⒯
U+2513	┓
U+2593	▓
U+25B3	△
U+2613	☓
U+2713	✓
U+27D3	⟓
U+2813	⠓
U+2913	⤓
U+2993	⦓
U+2A13	⨓
U+2B13	⬓
U+00BF	¿
U+2024	․
U+20B4	₴
U+2129	℩
U+21A4	↤
U+2214	∔
U+2314	⌔
U+2414	␔
U+24B0	⒰
U+2514	└
U+2594	▔
U+25B4	▴
U+2614	☔
U+2714	✔
U+27D4	⟔
U+2814	⠔
U+2914	⤔
U+2994	⦔
U+2A14	⨔
U+2B14	⬔
U+2025	‥
U+20B5	₵
U+212E	℮
U+21A5	↥
U+2215	∕
U+2315	⌕
U+2415	␕
U+24B1	⒱
U+2515	┕
U+2595	▕
U+25B5	▵
U+2615	☕
U+2715	✕
U+27D5	⟕
U+2815	⠕
U+2915	⤕
U+2995	⦕
U+2A15	⨕
U+2B15	⬕
U+2026	…
U+20B6	₶
U+213A	℺
U+21A6	↦
U+2216	∖
U+2316	⌖
U+2416	␖
U+24B2	⒲
U+2516	┖
U+2596	▖
U+25B6	▶
U+2616	☖
U+2716	✖
U+27D6	⟖
U+2816	⠖
U+2916	⤖
U+2996	⦖
U+2A16	⨖
U+2B16	⬖
U+2027	‧
U+20B7	₷
U+213B	℻
U+21A7	↧
U+2217	∗
U+2317	⌗
U+2417	␗
U+24B3	⒳
U+2517	┗
U+2597	▗
U+25B7	▷
U+2617	☗
U+2717	✗
U+27D7	⟗
U+2817	⠗
U+2917	⤗
U+2997	⦗
U+2A17	⨗
U+2B17	⬗
U+2030	‰
U+20B8	₸
U+2140	⅀
U+21A8	↨
U+2218	∘
U+2318	⌘
U+2418	␘
U+24B4	⒴
U+2518	┘
U+2598	▘
U+25B8	▸
U+2618	☘
U+2718	✘
U+27D8	⟘
U+2818	⠘
U+2918	⤘
U+2998	⦘
U+2A18	⨘
U+2B18	⬘
U+2031	‱
U+20B9	₹
U+2141	⅁
U+21A9	↩
U+2219	∙
U+2319	⌙
U+2419	␙
U+24B5	⒵
U+2519	┙
U+2599	▙
U+25B9	▹
U+2619	☙
U+2719	✙
U+27D9	⟙
U+2819	⠙
U+2919	⤙
U+2999	⦙
U+2A19	⨙
U+2B19	⬙
U+2032	′
U+20BA	₺
U+2142	⅂
U+21AA	↪
U+221A	√
U+231A	⌚
U+241A	␚
U+24B6	Ⓐ
U+251A	┚
U+259A	▚
U+25BA	►
U+261A	☚
U+271A	✚
U+27DA	⟚
U+281A	⠚
U+291A	⤚
U+299A	⦚
U+2A1A	⨚
U+2B1A	⬚
U+2033	″
U+20BB	₻
U+2143	⅃
U+21AB	↫
U+221B	∛
U+231B	⌛
U+241B	␛
U+24B7	Ⓑ
U+251B	┛
U+259B	▛
U+25BB	▻
U+261B	☛
U+271B	✛
U+27DB	⟛
U+281B	⠛
U+291B	⤛
U+299B	⦛
U+2A1B	⨛
U+2B1B	⬛
U+2034	‴
U+20BC	₼
U+2144	⅄
U+21AC	↬
U+221C	∜
U+231C	⌜
U+241C	␜
U+24B8	Ⓒ
U+251C	├
U+259C	▜
U+25BC	▼
U+261C	☜
U+271C	✜
U+27DC	⟜
U+281C	⠜
U+291C	⤜
U+299C	⦜
U+2A1C	⨜
U+2B1C	⬜
U+2035	‵
U+20BD	₽
U+214A	⅊
U+21AD	↭
U+221D	∝
U+231D	⌝
U+241D	␝
U+24B9	Ⓓ
U+251D	┝
U+259D	▝
U+25BD	▽
U+261D	☝
U+271D	✝
U+27DD	⟝
U+281D	⠝
U+291D	⤝
U+299D	⦝
U+2A1D	⨝
U+2B1D	⬝
U+2036	‶
U+20BE	₾
U+214B	⅋
U+21AE	↮
U+221E	∞
U+231E	⌞
U+241E	␞
U+24BA	Ⓔ
U+251E	┞
U+259E	▞
U+25BE	▾
U+261E	☞
U+271E	✞
U+27DE	⟞
U+281E	⠞
U+291E	⤞
U+299E	⦞
U+2A1E	⨞
U+2B1E	⬞
U+2037	‷
U+20BF	₿
U+214C	⅌
U+21AF	↯
U+221F	∟
U+231F	⌟
U+241F	␟
U+24BB	Ⓕ
U+251F	┟
U+259F	▟
U+25BF	▿
U+261F	☟
U+271F	✟
U+27DF	⟟
U+281F	⠟
U+291F	⤟
U+299F	⦟
U+2A1F	⨟
U+2B1F	⬟
U+2038	‸
U+20C0	⃀
U+214D	⅍
U+21B0	↰
U+2220	∠
U+2320	⌠
U+2420	␠
U+24BC	Ⓖ
U+2520	┠
U+25C0	◀
U+2620	☠
U+2720	✠
U+27E0	⟠
U+2820	⠠
U+2920	⤠
U+29A0	⦠
U+2A20	⨠
U+2B20	⬠
U+2039	‹
U+214F	⅏
U+21B1	↱
U+2221	∡
U+2321	⌡
U+2421	␡
U+24BD	Ⓗ
U+2521	┡
U+25C1	◁
U+2621	☡
U+2721	✡
U+27E1	⟡
U+2821	⠡
U+2921	⤡
U+29A1	⦡
U+2A21	⨡
U+2B21	⬡
U+203A	›
U+21B2	↲
U+2222	∢
U+2322	⌢
U+2422	␢
U+24BE	Ⓘ
U+2522	┢
U+25C2	◂
U+2622	☢
U+2722	✢
U+27E2	⟢
U+2822	⠢
U+2922	⤢
U+29A2	⦢
U+2A22	⨢
U+2B22	⬢
U+203B	※
U+21B3	↳
U+2223	∣
U+2323	⌣
U+2423	␣
U+24BF	Ⓙ
U+2523	┣
U+25C3	◃
U+2623	☣
U+2723	✣
U+27E3	⟣
U+2823	⠣
U+2923	⤣
U+29A3	⦣
U+2A23	⨣
U+2B23	⬣
U+203C	‼
U+21B4	↴
U+2224	∤
U+2324	⌤
U+2424	␤
U+24C0	Ⓚ
U+2524	┤
U+25C4	◄
U+2624	☤
U+2724	✤
U+27E4	⟤
U+2824	⠤
U+2924	⤤
U+29A4	⦤
U+2A24	⨤
U+2B24	⬤
U+203D	‽
U+21B5	↵
U+2225	∥
U+2325	⌥
U+2425	␥
U+24C1	Ⓛ
U+2525	┥
U+25C5	◅
U+2625	☥
U+2725	✥
U+27E5	⟥
U+2825	⠥
U+2925	⤥
U+29A5	⦥
U+2A25	⨥
U+2B25	⬥
U+203E	‾
U+21B6	↶
U+2226	∦
U+2326	⌦
U+2426	␦
U+24C2	Ⓜ
U+2526	┦
U+25C6	◆
U+2626	☦
U+2726	✦
U+27E6	⟦
U+2826	⠦
U+2926	⤦
U+29A6	⦦
U+2A26	⨦
U+2B26	⬦
U+203F	‿
U+21B7	↷
U+2227	∧
U+2327	⌧
U+24C3	Ⓝ
U+2527	┧
U+25C7	◇
U+2627	☧
U+2727	✧
U+27E7	⟧
U+2827	⠧
U+2927	⤧
U+29A7	⦧
U+2A27	⨧
U+2B27	⬧
U+2040	⁀
U+21B8	↸
U+2228	∨
U+2328	⌨
U+24C4	Ⓞ
U+2528	┨
U+25C8	◈
U+2628	☨
U+2728	✨
U+27E8	⟨
U+2828	⠨
U+2928	⤨
U+29A8	⦨
U+2A28	⨨
U+2B28	⬨
U+2041	⁁
U+21B9	↹
U+2229	∩
U+2329	〈
U+24C5	Ⓟ
U+2529	┩
U+25C9	◉
U+2629	☩
U+2729	✩
U+27E9	⟩
U+2829	⠩
U+2929	⤩
U+29A9	⦩
U+2A29	⨩
U+2B29	⬩
U+2042	⁂
U+21BA	↺
U+222A	∪
U+232A	〉
U+24C6	Ⓠ
U+252A	┪
U+25CA	◊
U+262A	☪
U+272A	✪
U+27EA	⟪
U+282A	⠪
U+292A	⤪
U+29AA	⦪
U+2A2A	⨪
U+2B2A	⬪
U+2043	⁃
U+21BB	↻
U+222B	∫
U+232B	⌫
U+24C7	Ⓡ
U+252B	┫
U+25CB	○
U+262B	☫
U+272B	✫
U+27EB	⟫
U+282B	⠫
U+292B	⤫
U+29AB	⦫
U+2A2B	⨫
U+2B2B	⬫
U+2044	⁄
U+21BC	↼
U+222C	∬
U+232C	⌬
U+24C8	Ⓢ
U+252C	┬
U+25CC	◌
U+262C	☬
U+272C	✬
U+27EC	⟬
U+282C	⠬
U+292C	⤬
U+29AC	⦬
U+2A2C	⨬
U+2B2C	⬬
U+2045	⁅
U+21BD	↽
U+222D	∭
U+232D	⌭
U+24C9	Ⓣ
U+252D	┭
U+25CD	◍
U+262D	☭
U+272D	✭
U+27ED	⟭
U+282D	⠭
U+292D	⤭
U+29AD	⦭
U+2A2D	⨭
U+2B2D	⬭
U+2046	⁆
U+21BE	↾
U+222E	∮
U+232E	⌮
U+24CA	Ⓤ
U+252E	┮
U+25CE	◎
U+262E	☮
U+272E	✮
U+27EE	⟮
U+282E	⠮
U+292E	⤮
U+29AE	⦮
U+2A2E	⨮
U+2B2E	⬮
U+2047	⁇
U+21BF	↿
U+222F	∯
U+232F	⌯
U+24CB	Ⓥ
U+252F	┯
U+25CF	●
U+262F	☯
U+272F	✯
U+27EF	⟯
U+282F	⠯
U+292F	⤯
U+29AF	⦯
U+2A2F	⨯
U+2B2F	⬯
U+2048	⁈
U+21C0	⇀
U+2230	∰
U+2330	⌰
U+24CC	Ⓦ
U+2530	┰
U+25D0	◐
U+2630	☰
U+2730	✰
U+2830	⠰
U+2930	⤰
U+29B0	⦰
U+2A30	⨰
U+2B30	⬰
U+2049	⁉
U+21C1	⇁
U+2231	∱
U+2331	⌱
U+24CD	Ⓧ
U+2531	┱
U+25D1	◑
U+2631	☱
U+2731	✱
U+2831	⠱
U+2931	⤱
U+29B1	⦱
U+2A31	⨱
U+2B31	⬱
U+204A	⁊
U+21C2	⇂
U+2232	∲
U+2332	⌲
U+24CE	Ⓨ
U+2532	┲
U+25D2	◒
U+2632	☲
U+2732	✲
U+2832	⠲
U+2932	⤲
U+29B2	⦲
U+2A32	⨲
U+2B32	⬲
U+204B	⁋
U+21C3	⇃
U+2233	∳
U+2333	⌳
U+24CF	Ⓩ
U+2533	┳
U+25D3	◓
U+2633	☳
U+2733	✳
U+2833	⠳
U+2933	⤳
U+29B3	⦳
U+2A33	⨳
U+2B33	⬳
U+204C	⁌
U+21C4	⇄
U+2234	∴
U+2334	⌴
U+24D0	ⓐ
U+2534	┴
U+25D4	◔
U+2634	☴
U+2734	✴
U+2834	⠴
U+2934	⤴
U+29B4	⦴
U+2A34	⨴
U+2B34	⬴
U+204D	⁍
U+21C5	⇅
U+2235	∵
U+2335	⌵
U+24D1	ⓑ
U+2535	┵
U+25D5	◕
U+2635	☵
U+2735	✵
U+2835	⠵
U+2935	⤵
U+29B5	⦵
U+2A35	⨵
U+2B35	⬵
U+204E	⁎
U+21C6	⇆
U+2236	∶
U+2336	⌶
U+24D2	ⓒ
U+2536	┶
U+25D6	◖
U+2636	☶
U+2736	✶
U+2836	⠶
U+2936	⤶
U+29B6	⦶
U+2A36	⨶
U+2B36	⬶
U+204F	⁏
U+21C7	⇇
U+2237	∷
U+2337	⌷
U+24D3	ⓓ
U+2537	┷
U+25D7	◗
U+2637	☷
U+2737	✷
U+2837	⠷
U+2937	⤷
U+29B7	⦷
U+2A37	⨷
U+2B37	⬷
U+2050	⁐
U+21C8	⇈
U+2238	∸
U+2338	⌸
U+24D4	ⓔ
U+2538	┸
U+25D8	◘
U+2638	☸
U+2738	✸
U+2838	⠸
U+2938	⤸
U+29B8	⦸
U+2A38	⨸
U+2B38	⬸
U+2051	⁑
U+21C9	⇉
U+2239	∹
U+2339	⌹
U+24D5	ⓕ
U+2539	┹
U+25D9	◙
U+2639	☹
U+2739	✹
U+2839	⠹
U+2939	⤹
U+29B9	⦹
U+2A39	⨹
U+2B39	⬹
U+2052	⁒
U+21CA	⇊
U+223A	∺
U+233A	⌺
U+24D6	ⓖ
U+253A	┺
U+25DA	◚
U+263A	☺
U+273A	✺
U+283A	⠺
U+293A	⤺
U+29BA	⦺
U+2A3A	⨺
U+2B3A	⬺
U+2053	⁓
U+21CB	⇋
U+223B	∻
U+233B	⌻
U+24D7	ⓗ
U+253B	┻
U+25DB	◛
U+263B	☻
U+273B	✻
U+283B	⠻
U+293B	⤻
U+29BB	⦻
U+2A3B	⨻
U+2B3B	⬻
U+2054	⁔
U+21CC	⇌
U+223C	∼
U+233C	⌼
U+24D8	ⓘ
U+253C	┼
U+25DC	◜
U+263C	☼
U+273C	✼
U+283C	⠼
U+293C	⤼
U+29BC	⦼
U+2A3C	⨼
U+2B3C	⬼
U+2055	⁕
U+21CD	⇍
U+223D	∽
U+233D	⌽
U+24D9	ⓙ
U+253D	┽
U+25DD	◝
U+263D	☽
U+273D	✽
U+283D	⠽
U+293D	⤽
U+29BD	⦽
U+2A3D	⨽
U+2B3D	⬽
U+2056	⁖
U+21CE	⇎
U+223E	∾
U+233E	⌾
U+24DA	ⓚ
U+253E	┾
U+25DE	◞
U+263E	☾
U+273E	✾
U+283E	⠾
U+293E	⤾
U+29BE	⦾
U+2A3E	⨾
U+2B3E	⬾
U+2057	⁗
U+21CF	⇏
U+223F	∿
U+233F	⌿
U+24DB	ⓛ
U+253F	┿
U+25DF	◟
U+263F	☿
U+273F	✿
U+283F	⠿
U+293F	⤿
U+29BF	⦿
U+2A3F	⨿
U+2B3F	⬿
U+2058	⁘
U+21D0	⇐
U+2240	≀
U+2340	⍀
U+24DC	ⓜ
U+2540	╀
U+25E0	◠
U+2640	♀
U+2740	❀
U+2840	⡀
U+2940	⥀
U+29C0	⧀
U+2A40	⩀
U+2B40	⭀
U+2059	⁙
U+21D1	⇑
U+2241	≁
U+2341	⍁
U+24DD	ⓝ
U+2541	╁
U+25E1	◡
U+2641	♁
U+2741	❁
U+2841	⡁
U+2941	⥁
U+29C1	⧁
U+2A41	⩁
U+2B41	⭁
U+205A	⁚
U+21D2	⇒
U+2242	≂
U+2342	⍂
U+24DE	ⓞ
U+2542	╂
U+25E2	◢
U+2642	♂
U+2742	❂
U+2842	⡂
U+2942	⥂
U+29C2	⧂
U+2A42	⩂
U+2B42	⭂
U+205B	⁛
U+21D3	⇓
U+2243	≃
U+2343	⍃
U+24DF	ⓟ
U+2543	╃
U+25E3	◣
U+2643	♃
U+2743	❃
U+2843	⡃
U+2943	⥃
U+29C3	⧃
U+2A43	⩃
U+2B43	⭃
U+205C	⁜
U+21D4	⇔
U+2244	≄
U+2344	⍄
U+24E0	ⓠ
U+2544	╄
U+25E4	◤
U+2644	♄
U+2744	❄
U+2844	⡄
U+2944	⥄
U+29C4	⧄
U+2A44	⩄
```

### Scripts / Unicode Code Points — letters and characters from different writing systems (1,200 code points; source: `SCRIPT_CODEPOINTS`)

```text
U+00C0	À
U+0370	Ͱ
U+0400	Ѐ
U+0531	Ա
U+05D0	א
U+0620	ؠ
U+0904	ऄ
U+0980	ঀ
U+0A05	ਅ
U+0B05	ଅ
U+0B83	ஃ
U+0C05	అ
U+0C80	ಀ
U+0D04	ഄ
U+0E01	ก
U+0E81	ກ
U+10A0	Ⴀ
U+1100	ᄀ
U+3041	ぁ
U+30A1	ァ
U+3105	ㄅ
U+3400	㐀
U+4E00	一
U+AC00	가
U+FF21	Ａ
U+00C1	Á
U+0371	ͱ
U+0401	Ё
U+0532	Բ
U+05D1	ב
U+0621	ء
U+0905	अ
U+0985	অ
U+0A06	ਆ
U+0B06	ଆ
U+0B85	அ
U+0C06	ఆ
U+0C85	ಅ
U+0D05	അ
U+0E02	ข
U+0E82	ຂ
U+10A1	Ⴁ
U+1101	ᄁ
U+3042	あ
U+30A2	ア
U+3106	ㄆ
U+3401	㐁
U+4E01	丁
U+AC01	각
U+FF22	Ｂ
U+00C2	Â
U+0372	Ͳ
U+0402	Ђ
U+0533	Գ
U+05D2	ג
U+0622	آ
U+0906	आ
U+0986	আ
U+0A07	ਇ
U+0B07	ଇ
U+0B86	ஆ
U+0C07	ఇ
U+0C86	ಆ
U+0D06	ആ
U+0E03	ฃ
U+0E84	ຄ
U+10A2	Ⴂ
U+1102	ᄂ
U+3043	ぃ
U+30A3	ィ
U+3107	ㄇ
U+3402	㐂
U+4E02	丂
U+AC02	갂
U+FF23	Ｃ
U+00C3	Ã
U+0373	ͳ
U+0403	Ѓ
U+0534	Դ
U+05D3	ד
U+0623	أ
U+0907	इ
U+0987	ই
U+0A08	ਈ
U+0B08	ଈ
U+0B87	இ
U+0C08	ఈ
U+0C87	ಇ
U+0D07	ഇ
U+0E04	ค
U+0E86	ຆ
U+10A3	Ⴃ
U+1103	ᄃ
U+3044	い
U+30A4	イ
U+3108	ㄈ
U+3403	㐃
U+4E03	七
U+AC03	갃
U+FF24	Ｄ
U+00C4	Ä
U+0374	ʹ
U+0404	Є
U+0535	Ե
U+05D4	ה
U+0624	ؤ
U+0908	ई
U+0988	ঈ
U+0A09	ਉ
U+0B09	ଉ
U+0B88	ஈ
U+0C09	ఉ
U+0C88	ಈ
U+0D08	ഈ
U+0E05	ฅ
U+0E87	ງ
U+10A4	Ⴄ
U+1104	ᄄ
U+3045	ぅ
U+30A5	ゥ
U+3109	ㄉ
U+3404	㐄
U+4E04	丄
U+AC04	간
U+FF25	Ｅ
U+00C5	Å
U+0376	Ͷ
U+0405	Ѕ
U+0536	Զ
U+05D5	ו
U+0625	إ
U+0909	उ
U+0989	উ
U+0A0A	ਊ
U+0B0A	ଊ
U+0B89	உ
U+0C0A	ఊ
U+0C89	ಉ
U+0D09	ഉ
U+0E06	ฆ
U+0E88	ຈ
U+10A5	Ⴅ
U+1105	ᄅ
U+3046	う
U+30A6	ウ
U+310A	ㄊ
U+3405	㐅
U+4E05	丅
U+AC05	갅
U+FF26	Ｆ
U+00C6	Æ
U+0377	ͷ
U+0406	І
U+0537	Է
U+05D6	ז
U+0626	ئ
U+090A	ऊ
U+098A	ঊ
U+0A0F	ਏ
U+0B0B	ଋ
U+0B8A	ஊ
U+0C0B	ఋ
U+0C8A	ಊ
U+0D0A	ഊ
U+0E07	ง
U+0E89	ຉ
U+10A6	Ⴆ
U+1106	ᄆ
U+3047	ぇ
U+30A7	ェ
U+310B	ㄋ
U+3406	㐆
U+4E06	丆
U+AC06	갆
U+FF27	Ｇ
U+00C7	Ç
U+037A	ͺ
U+0407	Ї
U+0538	Ը
U+05D7	ח
U+0627	ا
U+090B	ऋ
U+098B	ঋ
U+0A10	ਐ
U+0B0C	ଌ
U+0B8E	எ
U+0C0C	ఌ
U+0C8B	ಋ
U+0D0B	ഋ
U+0E08	จ
U+0E8A	ຊ
U+10A7	Ⴇ
U+1107	ᄇ
U+3048	え
U+30A8	エ
U+310C	ㄌ
U+3407	㐇
U+4E07	万
U+AC07	갇
U+FF28	Ｈ
U+00C8	È
U+037B	ͻ
U+0408	Ј
U+0539	Թ
U+05D8	ט
U+0628	ب
U+090C	ऌ
U+098C	ঌ
U+0A13	ਓ
U+0B0F	ଏ
U+0B8F	ஏ
U+0C0E	ఎ
U+0C8C	ಌ
U+0D0C	ഌ
U+0E09	ฉ
U+0E8C	ຌ
U+10A8	Ⴈ
U+1108	ᄈ
U+3049	ぉ
U+30A9	ォ
U+310D	ㄍ
U+3408	㐈
U+4E08	丈
U+AC08	갈
U+FF29	Ｉ
U+00C9	É
U+037C	ͼ
U+0409	Љ
U+053A	Ժ
U+05D9	י
U+0629	ة
U+090D	ऍ
U+098F	এ
U+0A14	ਔ
U+0B10	ଐ
U+0B90	ஐ
U+0C0F	ఏ
U+0C8E	ಎ
U+0D0E	എ
U+0E0A	ช
U+0E8D	ຍ
U+10A9	Ⴉ
U+1109	ᄉ
U+304A	お
U+30AA	オ
U+310E	ㄎ
U+3409	㐉
U+4E09	三
U+AC09	갉
U+FF2A	Ｊ
U+00CA	Ê
U+037D	ͽ
U+040A	Њ
U+053B	Ի
U+05DA	ך
U+062A	ت
U+090E	ऎ
U+0990	ঐ
U+0A15	ਕ
U+0B13	ଓ
U+0B92	ஒ
U+0C10	ఐ
U+0C8F	ಏ
U+0D0F	ഏ
U+0E0B	ซ
U+0E8E	ຎ
U+10AA	Ⴊ
U+110A	ᄊ
U+304B	か
U+30AB	カ
U+310F	ㄏ
U+340A	㐊
U+4E0A	上
U+AC0A	갊
U+FF2B	Ｋ
U+00CB	Ë
U+037F	Ϳ
U+040B	Ћ
U+053C	Լ
U+05DB	כ
U+062B	ث
U+090F	ए
U+0993	ও
U+0A16	ਖ
U+0B14	ଔ
U+0B93	ஓ
U+0C12	ఒ
U+0C90	ಐ
U+0D10	ഐ
U+0E0C	ฌ
U+0E8F	ຏ
U+10AB	Ⴋ
U+110B	ᄋ
U+304C	が
U+30AC	ガ
U+3110	ㄐ
U+340B	㐋
U+4E0B	下
U+AC0B	갋
U+FF2C	Ｌ
U+00CC	Ì
U+0386	Ά
U+040C	Ќ
U+053D	Խ
U+05DC	ל
U+062C	ج
U+0910	ऐ
U+0994	ঔ
U+0A17	ਗ
U+0B15	କ
U+0B94	ஔ
U+0C13	ఓ
U+0C92	ಒ
U+0D12	ഒ
U+0E0D	ญ
U+0E90	ຐ
U+10AC	Ⴌ
U+110C	ᄌ
U+304D	き
U+30AD	キ
U+3111	ㄑ
U+340C	㐌
U+4E0C	丌
U+AC0C	갌
U+FF2D	Ｍ
U+00CD	Í
U+0388	Έ
U+040D	Ѝ
U+053E	Ծ
U+05DD	ם
U+062D	ح
U+0911	ऑ
U+0995	ক
U+0A18	ਘ
U+0B16	ଖ
U+0B95	க
U+0C14	ఔ
U+0C93	ಓ
U+0D13	ഓ
U+0E0E	ฎ
U+0E91	ຑ
U+10AD	Ⴍ
U+110D	ᄍ
U+304E	ぎ
U+30AE	ギ
U+3112	ㄒ
U+340D	㐍
U+4E0D	不
U+AC0D	갍
U+FF2E	Ｎ
U+00CE	Î
U+0389	Ή
U+040E	Ў
U+053F	Կ
U+05DE	מ
U+062E	خ
U+0912	ऒ
U+0996	খ
U+0A19	ਙ
U+0B17	ଗ
U+0B99	ங
U+0C15	క
U+0C94	ಔ
U+0D14	ഔ
U+0E0F	ฏ
U+0E92	ຒ
U+10AE	Ⴎ
U+110E	ᄎ
U+304F	く
U+30AF	ク
U+3113	ㄓ
U+340E	㐎
U+4E0E	与
U+AC0E	갎
U+FF2F	Ｏ
U+00CF	Ï
U+038A	Ί
U+040F	Џ
U+0540	Հ
U+05DF	ן
U+062F	د
U+0913	ओ
U+0997	গ
U+0A1A	ਚ
U+0B18	ଘ
U+0B9A	ச
U+0C16	ఖ
U+0C95	ಕ
U+0D15	ക
U+0E10	ฐ
U+0E93	ຓ
U+10AF	Ⴏ
U+110F	ᄏ
U+3050	ぐ
U+30B0	グ
U+3114	ㄔ
U+340F	㐏
U+4E0F	丏
U+AC0F	갏
U+FF30	Ｐ
U+00D0	Ð
U+038C	Ό
U+0410	А
U+0541	Ձ
U+05E0	נ
U+0630	ذ
U+0914	औ
U+0998	ঘ
U+0A1B	ਛ
U+0B19	ଙ
U+0B9C	ஜ
U+0C17	గ
U+0C96	ಖ
U+0D16	ഖ
U+0E11	ฑ
U+0E94	ດ
U+10B0	Ⴐ
U+1110	ᄐ
U+3051	け
U+30B1	ケ
U+3115	ㄕ
U+3410	㐐
U+4E10	丐
U+AC10	감
U+FF31	Ｑ
U+00D1	Ñ
U+038E	Ύ
U+0411	Б
U+0542	Ղ
U+05E1	ס
U+0631	ر
U+0915	क
U+0999	ঙ
U+0A1C	ਜ
U+0B1A	ଚ
U+0B9E	ஞ
U+0C18	ఘ
U+0C97	ಗ
U+0D17	ഗ
U+0E12	ฒ
U+0E95	ຕ
U+10B1	Ⴑ
U+1111	ᄑ
U+3052	げ
U+30B2	ゲ
U+3116	ㄖ
U+3411	㐑
U+4E11	丑
U+AC11	갑
U+FF32	Ｒ
U+00D2	Ò
U+038F	Ώ
U+0412	В
U+0543	Ճ
U+05E2	ע
U+0632	ز
U+0916	ख
U+099A	চ
U+0A1D	ਝ
U+0B1B	ଛ
U+0B9F	ட
U+0C19	ఙ
U+0C98	ಘ
U+0D18	ഘ
U+0E13	ณ
U+0E96	ຖ
U+10B2	Ⴒ
U+1112	ᄒ
U+3053	こ
U+30B3	コ
U+3117	ㄗ
U+3412	㐒
U+4E12	丒
U+AC12	값
U+FF33	Ｓ
U+00D3	Ó
U+0390	ΐ
U+0413	Г
U+0544	Մ
U+05E3	ף
U+0633	س
U+0917	ग
U+099B	ছ
U+0A1E	ਞ
U+0B1C	ଜ
U+0BA3	ண
U+0C1A	చ
U+0C99	ಙ
U+0D19	ങ
U+0E14	ด
U+0E97	ທ
U+10B3	Ⴓ
U+1113	ᄓ
U+3054	ご
U+30B4	ゴ
U+3118	ㄘ
U+3413	㐓
U+4E13	专
U+AC13	갓
U+FF34	Ｔ
U+00D4	Ô
U+0391	Α
U+0414	Д
U+0545	Յ
U+05E4	פ
U+0634	ش
U+0918	घ
U+099C	জ
U+0A1F	ਟ
U+0B1D	ଝ
U+0BA4	த
U+0C1B	ఛ
U+0C9A	ಚ
U+0D1A	ച
U+0E15	ต
U+0E98	ຘ
U+10B4	Ⴔ
U+1114	ᄔ
U+3055	さ
U+30B5	サ
U+3119	ㄙ
U+3414	㐔
U+4E14	且
U+AC14	갔
U+FF35	Ｕ
U+00D5	Õ
U+0392	Β
U+0415	Е
U+0546	Ն
U+05E5	ץ
U+0635	ص
U+0919	ङ
U+099D	ঝ
U+0A20	ਠ
U+0B1E	ଞ
U+0BA8	ந
U+0C1C	జ
U+0C9B	ಛ
U+0D1B	ഛ
U+0E16	ถ
U+0E99	ນ
U+10B5	Ⴕ
U+1115	ᄕ
U+3056	ざ
U+30B6	ザ
U+311A	ㄚ
U+3415	㐕
U+4E15	丕
U+AC15	강
U+FF36	Ｖ
U+00D6	Ö
U+0393	Γ
U+0416	Ж
U+0547	Շ
U+05E6	צ
U+0636	ض
U+091A	च
U+099E	ঞ
U+0A21	ਡ
U+0B1F	ଟ
U+0BA9	ன
U+0C1D	ఝ
U+0C9C	ಜ
U+0D1C	ജ
U+0E17	ท
U+0E9A	ບ
U+10B6	Ⴖ
U+1116	ᄖ
U+3057	し
U+30B7	シ
U+311B	ㄛ
U+3416	㐖
U+4E16	世
U+AC16	갖
U+FF37	Ｗ
U+00D8	Ø
U+0394	Δ
U+0417	З
U+0548	Ո
U+05E7	ק
U+0637	ط
U+091B	छ
U+099F	ট
U+0A22	ਢ
U+0B20	ଠ
U+0BAA	ப
U+0C1E	ఞ
U+0C9D	ಝ
U+0D1D	ഝ
U+0E18	ธ
U+0E9B	ປ
U+10B7	Ⴗ
U+1117	ᄗ
U+3058	じ
U+30B8	ジ
U+311C	ㄜ
U+3417	㐗
U+4E17	丗
U+AC17	갗
U+FF38	Ｘ
U+00D9	Ù
U+0395	Ε
U+0418	И
U+0549	Չ
U+05E8	ר
U+0638	ظ
U+091C	ज
U+09A0	ঠ
U+0A23	ਣ
U+0B21	ଡ
U+0BAE	ம
U+0C1F	ట
U+0C9E	ಞ
U+0D1E	ഞ
U+0E19	น
U+0E9C	ຜ
U+10B8	Ⴘ
U+1118	ᄘ
U+3059	す
U+30B9	ス
U+311D	ㄝ
U+3418	㐘
U+4E18	丘
U+AC18	갘
U+FF39	Ｙ
U+00DA	Ú
U+0396	Ζ
U+0419	Й
U+054A	Պ
U+05E9	ש
U+0639	ع
U+091D	झ
U+09A1	ড
U+0A24	ਤ
U+0B22	ଢ
U+0BAF	ய
U+0C20	ఠ
U+0C9F	ಟ
U+0D1F	ട
U+0E1A	บ
U+0E9D	ຝ
U+10B9	Ⴙ
U+1119	ᄙ
U+305A	ず
U+30BA	ズ
U+311E	ㄞ
U+3419	㐙
U+4E19	丙
U+AC19	같
U+FF3A	Ｚ
U+00DB	Û
U+0397	Η
U+041A	К
U+054B	Ջ
U+05EA	ת
U+063A	غ
U+091E	ञ
U+09A2	ঢ
U+0A25	ਥ
U+0B23	ଣ
U+0BB0	ர
U+0C21	డ
U+0CA0	ಠ
U+0D20	ഠ
U+0E1B	ป
U+0E9E	ພ
U+10BA	Ⴚ
U+111A	ᄚ
U+305B	せ
U+30BB	セ
U+311F	ㄟ
U+341A	㐚
U+4E1A	业
U+AC1A	갚
U+FF41	ａ
U+00DC	Ü
U+0398	Θ
U+041B	Л
U+054C	Ռ
U+05EF	ׯ
U+063B	ػ
U+091F	ट
U+09A3	ণ
U+0A26	ਦ
U+0B24	ତ
U+0BB1	ற
U+0C22	ఢ
U+0CA1	ಡ
U+0D21	ഡ
U+0E1C	ผ
U+0E9F	ຟ
U+10BB	Ⴛ
U+111B	ᄛ
U+305C	ぜ
U+30BC	ゼ
U+3120	ㄠ
U+341B	㐛
U+4E1B	丛
U+AC1B	갛
U+FF42	ｂ
U+00DD	Ý
U+0399	Ι
U+041C	М
U+054D	Ս
U+05F0	װ
U+063C	ؼ
U+0920	ठ
U+09A4	ত
U+0A27	ਧ
U+0B25	ଥ
U+0BB2	ல
U+0C23	ణ
U+0CA2	ಢ
U+0D22	ഢ
U+0E1D	ฝ
U+0EA0	ຠ
U+10BC	Ⴜ
U+111C	ᄜ
U+305D	そ
U+30BD	ソ
U+3121	ㄡ
U+341C	㐜
U+4E1C	东
U+AC1C	개
U+FF43	ｃ
U+00DE	Þ
U+039A	Κ
U+041D	Н
U+054E	Վ
U+05F1	ױ
U+063D	ؽ
U+0921	ड
U+09A5	থ
U+0A28	ਨ
U+0B26	ଦ
U+0BB3	ள
U+0C24	త
U+0CA3	ಣ
U+0D23	ണ
U+0E1E	พ
U+0EA1	ມ
U+10BD	Ⴝ
U+111D	ᄝ
U+305E	ぞ
U+30BE	ゾ
U+3122	ㄢ
U+341D	㐝
U+4E1D	丝
U+AC1D	객
U+FF44	ｄ
U+00DF	ß
U+039B	Λ
U+041E	О
U+054F	Տ
U+05F2	ײ
U+063E	ؾ
U+0922	ढ
U+09A6	দ
U+0A2A	ਪ
U+0B27	ଧ
U+0BB4	ழ
U+0C25	థ
U+0CA4	ತ
U+0D24	ത
U+0E1F	ฟ
U+0EA2	ຢ
U+10BE	Ⴞ
U+111E	ᄞ
U+305F	た
U+30BF	タ
U+3123	ㄣ
U+341E	㐞
U+4E1E	丞
U+AC1E	갞
U+FF45	ｅ
U+00E0	à
U+039C	Μ
U+041F	П
U+0550	Ր
U+063F	ؿ
U+0923	ण
U+09A7	ধ
U+0A2B	ਫ
U+0B28	ନ
U+0BB5	வ
U+0C26	ద
U+0CA5	ಥ
U+0D25	ഥ
U+0E20	ภ
U+0EA3	ຣ
U+10BF	Ⴟ
U+111F	ᄟ
U+3060	だ
U+30C0	ダ
U+3124	ㄤ
U+341F	㐟
U+4E1F	丟
U+AC1F	갟
U+FF46	ｆ
U+00E1	á
U+039D	Ν
U+0420	Р
U+0551	Ց
U+0640	ـ
U+0924	त
U+09A8	ন
U+0A2C	ਬ
U+0B2A	ପ
U+0BB6	ஶ
U+0C27	ధ
U+0CA6	ದ
U+0D26	ദ
U+0E21	ม
U+0EA5	ລ
U+10C0	Ⴠ
U+1120	ᄠ
U+3061	ち
U+30C1	チ
U+3125	ㄥ
U+3420	㐠
U+4E20	丠
U+AC20	갠
U+FF47	ｇ
U+00E2	â
U+039E	Ξ
U+0421	С
U+0552	Ւ
U+0641	ف
U+0925	थ
U+09AA	প
U+0A2D	ਭ
U+0B2B	ଫ
U+0BB7	ஷ
U+0C28	న
U+0CA7	ಧ
U+0D27	ധ
U+0E22	ย
U+0EA7	ວ
U+10C1	Ⴡ
U+1121	ᄡ
U+3062	ぢ
U+30C2	ヂ
U+3126	ㄦ
U+3421	㐡
U+4E21	両
U+AC21	갡
U+FF48	ｈ
U+00E3	ã
U+039F	Ο
U+0422	Т
U+0553	Փ
U+0642	ق
U+0926	द
U+09AB	ফ
U+0A2E	ਮ
U+0B2C	ବ
U+0BB8	ஸ
U+0C2A	ప
U+0CA8	ನ
U+0D28	ന
U+0E23	ร
U+0EA8	ຨ
U+10C2	Ⴢ
U+1122	ᄢ
U+3063	っ
U+30C3	ッ
U+3127	ㄧ
U+3422	㐢
U+4E22	丢
U+AC22	갢
U+FF49	ｉ
U+00E4	ä
U+03A0	Π
U+0423	У
U+0554	Ք
U+0643	ك
U+0927	ध
U+09AC	ব
U+0A2F	ਯ
U+0B2D	ଭ
U+0BB9	ஹ
U+0C2B	ఫ
U+0CAA	ಪ
U+0D29	ഩ
U+0E24	ฤ
U+0EA9	ຩ
U+10C3	Ⴣ
U+1123	ᄣ
U+3064	つ
U+30C4	ツ
U+3128	ㄨ
U+3423	㐣
U+4E23	丣
U+AC23	갣
U+FF4A	ｊ
U+00E5	å
U+03A1	Ρ
U+0424	Ф
U+0555	Օ
U+0644	ل
U+0928	न
U+09AD	ভ
U+0A30	ਰ
U+0B2E	ମ
U+0BD0	ௐ
U+0C2C	బ
U+0CAB	ಫ
U+0D2A	പ
U+0E25	ล
U+0EAA	ສ
U+10C4	Ⴤ
U+1124	ᄤ
U+3065	づ
U+30C5	ヅ
U+3129	ㄩ
U+3424	㐤
U+4E24	两
U+AC24	갤
U+FF4B	ｋ
U+00E6	æ
U+03A3	Σ
U+0425	Х
U+0556	Ֆ
U+0645	م
U+0929	ऩ
U+09AE	ম
U+0A32	ਲ
U+0B2F	ଯ
U+0C2D	భ
U+0CAC	ಬ
U+0D2B	ഫ
U+0E26	ฦ
U+0EAB	ຫ
U+10C5	Ⴥ
U+1125	ᄥ
U+3066	て
U+30C6	テ
U+312A	ㄪ
U+3425	㐥
U+4E25	严
U+AC25	갥
U+FF4C	ｌ
U+00E7	ç
U+03A4	Τ
U+0426	Ц
U+0559	ՙ
U+0646	ن
U+092A	प
U+09AF	য
U+0A33	ਲ਼
U+0B30	ର
U+0C2E	మ
U+0CAD	ಭ
U+0D2C	ബ
U+0E27	ว
U+0EAC	ຬ
U+10C7	Ⴧ
U+1126	ᄦ
U+3067	で
U+30C7	デ
U+312B	ㄫ
U+3426	㐦
U+4E26	並
U+AC26	갦
U+FF4D	ｍ
U+00E8	è
U+03A5	Υ
U+0427	Ч
U+0560	ՠ
U+0647	ه
U+092B	फ
U+09B0	র
U+0A35	ਵ
U+0B32	ଲ
U+0C2F	య
U+0CAE	ಮ
U+0D2D	ഭ
U+0E28	ศ
U+0EAD	ອ
U+10CD	Ⴭ
U+1127	ᄧ
U+3068	と
U+30C8	ト
U+312C	ㄬ
U+3427	㐧
U+4E27	丧
U+AC27	갧
U+FF4E	ｎ
U+00E9	é
U+03A6	Φ
U+0428	Ш
U+0561	ա
U+0648	و
U+092C	ब
U+09B2	ল
U+0A36	ਸ਼
U+0B33	ଳ
U+0C30	ర
U+0CAF	ಯ
U+0D2E	മ
U+0E29	ษ
U+0EAE	ຮ
U+10D0	ა
U+1128	ᄨ
U+3069	ど
U+30C9	ド
U+312D	ㄭ
U+3428	㐨
U+4E28	丨
U+AC28	갨
U+FF4F	ｏ
U+00EA	ê
U+03A7	Χ
U+0429	Щ
U+0562	բ
U+0649	ى
U+092D	भ
U+09B6	শ
U+0A38	ਸ
U+0B35	ଵ
U+0C31	ఱ
U+0CB0	ರ
U+0D2F	യ
U+0E2A	ส
U+0EAF	ຯ
U+10D1	ბ
U+1129	ᄩ
U+306A	な
U+30CA	ナ
U+312E	ㄮ
U+3429	㐩
U+4E29	丩
U+AC29	갩
U+FF50	ｐ
U+00EB	ë
U+03A8	Ψ
U+042A	Ъ
U+0563	գ
U+064A	ي
U+092E	म
U+09B7	ষ
U+0A39	ਹ
U+0B36	ଶ
U+0C32	ల
U+0CB1	ಱ
U+0D30	ര
U+0E2B	ห
U+0EB0	ະ
U+10D2	გ
U+112A	ᄪ
U+306B	に
U+30CB	ニ
U+312F	ㄯ
U+342A	㐪
U+4E2A	个
U+AC2A	갪
U+FF51	ｑ
U+00EC	ì
U+03A9	Ω
U+042B	Ы
U+0564	դ
U+066E	ٮ
U+092F	य
U+09B8	স
U+0A59	ਖ਼
U+0B37	ଷ
U+0C33	ళ
U+0CB2	ಲ
U+0D31	റ
U+0E2C	ฬ
U+0EB2	າ
U+10D3	დ
U+112B	ᄫ
U+306C	ぬ
U+30CC	ヌ
U+342B	㐫
U+4E2B	丫
U+AC2B	갫
U+FF52	ｒ
U+00ED	í
U+03AA	Ϊ
U+042C	Ь
U+0565	ե
U+066F	ٯ
U+0930	र
U+09B9	হ
U+0A5A	ਗ਼
U+0B38	ସ
U+0C34	ఴ
U+0CB3	ಳ
U+0D32	ല
U+0E2D	อ
U+0EB3	ຳ
U+10D4	ე
U+112C	ᄬ
U+306D	ね
U+30CD	ネ
U+342C	㐬
U+4E2C	丬
U+AC2C	갬
U+FF53	ｓ
U+00EE	î
U+03AB	Ϋ
U+042D	Э
U+0566	զ
U+0671	ٱ
U+0931	ऱ
U+09BD	ঽ
U+0A5B	ਜ਼
U+0B39	ହ
U+0C35	వ
U+0CB5	ವ
U+0D33	ള
U+0E2E	ฮ
U+0EBD	ຽ
U+10D5	ვ
U+112D	ᄭ
U+306E	の
U+30CE	ノ
U+342D	㐭
U+4E2D	中
U+AC2D	갭
U+FF54	ｔ
U+00EF	ï
U+03AC	ά
U+042E	Ю
U+0567	է
U+0672	ٲ
U+0932	ल
U+09CE	ৎ
U+0A5C	ੜ
U+0B3D	ଽ
U+0C36	శ
U+0CB6	ಶ
U+0D34	ഴ
U+0E2F	ฯ
U+0EC0	ເ
U+10D6	ზ
U+112E	ᄮ
U+306F	は
U+30CF	ハ
U+342E	㐮
U+4E2E	丮
U+AC2E	갮
U+FF55	ｕ
U+00F0	ð
U+03AD	έ
U+042F	Я
U+0568	ը
U+0673	ٳ
U+0933	ळ
U+09DC	ড়
U+0A5E	ਫ਼
U+0B5C	ଡ଼
U+0C37	ష
U+0CB7	ಷ
U+0D35	വ
U+0E30	ะ
U+0EC1	ແ
U+10D7	თ
U+112F	ᄯ
U+3070	ば
U+30D0	バ
U+342F	㐯
U+4E2F	丯
U+AC2F	갯
U+FF56	ｖ
U+00F1	ñ
U+03AE	ή
U+0430	а
U+0569	թ
U+0674	ٴ
U+0934	ऴ
U+09DD	ঢ়
U+0A72	ੲ
U+0B5D	ଢ଼
U+0C38	స
U+0CB8	ಸ
U+0D36	ശ
U+0E32	า
U+0EC2	ໂ
U+10D8	ი
U+1130	ᄰ
U+3071	ぱ
U+30D1	パ
U+3430	㐰
U+4E30	丰
U+AC30	갰
U+FF57	ｗ
U+00F2	ò
U+03AF	ί
U+0431	б
U+056A	ժ
U+0675	ٵ
U+0935	व
U+09DF	য়
U+0A73	ੳ
U+0B5F	ୟ
U+0C39	హ
U+0CB9	ಹ
```

## 6. A-String Generation Positions

Each payload is inserted at every legal byte position (0 through `36 − UTF-8 byte length`) and at append position `z`. The total number of positional rules varies by payload length:

- The full position alphabet is `0 1 2 3 4 5 6 7 8 9 A B C D E F G H I J K L M N O P Q R S T U V W X Y Z`.
- A specific payload uses only the prefix through `36 − UTF-8 byte length`; e.g. a 9-byte payload ends at `R` (position 27), while a 4-byte emoji can end at `W` (position 32).
- Append position: `z` (available for every payload).
- The A-string operator requires Hashcat 8.1.0 or newer; earlier versions do not recognize it.

All groups and lists above are taken from the generator code in the supplied archive. Some characters may not render in every font or terminal; the `U+XXXX` notation identifies the character independently of its visual rendering.

The document is UTF-8 encoded.

## 7. Rule-File Serialization and Limits

The generator writes safe payloads as literal UTF-8 inside the `A` operator's
chosen delimiter. This avoids inflating ordinary phrases, emoji and scripts
into long `\xHH` sequences and is compatible with Hashcat's byte-oriented
A-string semantics. Payloads containing a backslash, a line-breaking/control
byte, or invalid UTF-8 use escaped-byte fallback form instead.

Positions are still the 37 Hashcat A positions: `0`–`Z` plus append `z`.
The payload's operation cost is its **UTF-8 byte length**, not its number of
Unicode code points. A complete rule chain must stay within Hashcat's 31
operation limit. Stage 2 generation, GA breeding and CELF preflight now enforce
that aggregate budget so overlong chains are not exported as invalid rules.

All RULEOPS rule-file consumers enforce a default source-line limit of 255
UTF-8 bytes (excluding CR/LF); Concentrator can choose a lower input limit but
cannot raise the shared default. This source-line safety limit is independent
of Hashcat's 31-operation limit: a valid A-string line can be longer than 31
characters while still containing no more than 31 operations.
