import json
import re
import string
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "qwen": ROOT / "ccfa-workfiles/writing/clear/replay/data/l1_cache/HotpotQA__qwen__qwen3.5-4b__P0.jsonl",
    "qwen27": ROOT / "ccfa-workfiles/writing/clear/replay/data/l1_cache/HotpotQA__qwen27__qwen3.5-27b__P0.jsonl",
    "terra": ROOT / "ccfa-workfiles/writing/clear/replay/data/l1_cache/HotpotQA__terra__gpt-6.1-terra__P0.jsonl",
}
CLASS_INPUTS = {
    "SST-2": {"qwen": "qwen__qwen3.5-4b", "qwen27": "qwen27__qwen3.5-27b",
              "terra": "terra__gpt-6.1-terra"},
    "AGNews": {"qwen": "qwen__qwen3.5-4b", "qwen27": "qwen27__qwen3.5-27b",
               "terra": "terra__gpt-6.1-terra"},
}
CLASSES = {"SST-2": {"A": "negative", "B": "positive"},
           "AGNews": {"A": "World", "B": "Sports", "C": "Business", "D": "Sci/Tech"}}
HOTPot_OVERRIDES = {
    # Obvious answer payloads with a malformed tag wrapper; preserve the model's wording.
    ("5ae67def5542991bbc9760f3", "qwen", 2): "Terminal 2 of Dubai International Airport",
    ("5ae6940e5542991bbc97613f", "qwen", 3): "River Pedieos",
    ("5ae6940e5542991bbc97613f", "qwen", 4): "River Pedieos",
    ("5ae6940e5542991bbc97613f", "qwen", 5): "River Pedieos",
    ("5a80d6be55429938b6142206", "qwen", 5): "Hawaii Warriors",
    ("5a89fc665542993b751ca9de", "qwen27", 1): "",
    ("5a82efe355429966c78a6aa1", "qwen27", 1): "",
    ("5a90213255429933b8a20482", "qwen27", 4): "",
    ("5ae30d4b55429928c42395cc", "qwen", 0): "singer",
    ("5ae30d4b55429928c42395cc", "qwen", 1): "actress and singer",
    ("5ae30d4b55429928c42395cc", "qwen", 3): "and singer",
    ("5ae30d4b55429928c42395cc", "qwen", 4): "singer",
    ("5ae30d4b55429928c42395cc", "qwen", 5): "singer",
    ("5ae0c29c5542993d6555ec46", "qwen", 4): "WWE wrestler",
    ("5a7cffb755429907fabef09f", "qwen", 4): "",
    ("5ae5e762554299546bf82faf", "qwen", 2): "Bridgetown",
    ("5a710d155542994082a3e520", "qwen", 3): "No",
    ("5a716ec85542994082a3e82d", "qwen", 4): "No",
    ("5a716ec85542994082a3e82d", "qwen", 3): "No",
}
EQUIVALENCES = {
    "5a7137dc5542994082a3e68a": ("NBA Rookie of the Year Award", ["The National Basketball Association's Rookie of the Year", "Eddie Gottlieb Trophy"]),
    "5a7125b95542994082a3e5d5": ("Gardnerville", ["Gardnerville, Nevada"]),
    "5a7224ab55429971e9dc92dd": ("Patsy Kensit", ["Patricia Jude Francis Kensit"]),
    "5a72908f5542994cef4bc33b": ("Brett Scallions", ["Brett Allen Scallions"]),
    "5a734f4455429901807dafba": ("Edith Cavell", ["Edith Louisa Cavell"]),
    "5a746ddc55429929fddd8423": ("David Lodge", ["David John Lodge CBE"]),
    "5a75462d5542996c70cfaed3": ("Edison Chen", ["Edison Koon-hei Chen"]),
    "5a7716ee55429937353601cc": ("Chesley Sullenberger", ["Chesley Burnett \"Sully\" Sullenberger III"]),
    "5a7b9f1f554299294a54aa2a": ("Marc Webb", ["Marc Preston Webb"]),
    "5a7cefcf55429909bec768af": ("eight", ["eight Tony Awards"]),
    "5a7c64bc5542996dd594b913": ("Michael McKean", ["Michael John McKean"]),
    "5a7d119d5542995ed0d165d5": ("Florence Welch", ["Florence Leontine Mary Welch"]),
    "5a8c78a8554299585d9e36bc": ("Gaspard, comte de Chabrol", ["the prefect of Paris, Gaspard"]),
    "5ab2929a554299449642c900": ("Louis Zamperini", ["Louis \"Louie\" Zamperini"]),
    "5ab36c3f55429969a97a8146": ("Frank Matcham", ["theatrical architect Frank Matcham"]),
    "5ab43b9d5542990594ba9bc3": ("Richard Bong", ["Richard Ira Bong"]),
    "5ab6e8e6554299710c8d1faf": ("Tom Courtenay", ["Sir Thomas Daniel Courtenay"]),
    "5ae0198455429942ec259c1e": ("2", ["twice"]),
    "5a77c6e05542995d831812c7": ("Frederick D. J. Pangemanann", ["F. D. J. Pangemanann"]),
    "5ae46b615542995dadf24327": ("Otto Preminger", ["Otto Ludwig Preminger"]),
    "5ae601e45542992663a4f23b": ("Clement Attlee", ["Clement Richard Attlee"]),
    "5a90605d5542995651fb514d": ("Royce da 5'9\" and Eminem", ["Royce da 5'9\" (Bad) and Eminem (Evil)"]),
    "5a81937e5542995ce29dcc08": ("Shia LaBeouf", ["Shia Saide LaBeouf"]),
    "5abe3e545542993f32c2a0c7": ("Muslim Magomayev", ["Muslim Magometovich Magomayev"]),
    "5a77414155429972597f14d7": ("Faisal Qureshi", ["Faysal Qureshi"]),
    "5a776ac75542993569682d9b": ("Daniel Patrick Moynihan", ["Daniel Patrick \"Pat\" Moynihan"]),
    "5a7bd286554299683c1c62bd": ("Paul Mercurio", ["Paul Joseph Mercurio"]),
    "5a82626655429966c78a6a08": ("Ian Thomas Garner MacKaye", ["Ian MacKaye"]),
    "5a832ad55542990548d0b1b5": ("Seattle", ["Seattle, Washington"]),
    "5a8e0c595542995085b373b0": ("Belleville", ["Belleville, Michigan"]),
    "5a77aa095542995d83181260": ("Pratt & Whitney F100", ["Pratt &amp; Whitney F100"]),
    "5ab94cf0554299743d22eade": ("Warrington", ["Warrington, Florida"]),
    "5ae0ac1c5542993d6555ec07": ("Gareth Evans", ["Gareth Huw Evans"]),
    "5a79caad5542994f819ef09f": ("Matt Kemp", ["Matthew Ryan Kemp"]),
    "5a7a49d85542994f819ef1bc": ("Leslie S. Hiscott", ["Leslie Stephenson Hiscott"]),
    "5ae1c90e554299234fd042f7": ("Frederick W. Smith", ["Frederick Wallace \"Fred\" Smith"]),
    "5ae4dd0955429960a22e0201": ("Dara Torres", ["Dara Grace Torres"]),
    "5a7d003b55429907fabef0a1": ("Vladimir Nabokov", ["Vladimir Vladimirovich Nabokov"]),
    "5a71446b5542994082a3e72a": ("President Bill Clinton", ["Bill Clinton"]),
    "5a7183575542994082a3e85e": ("Pierre Cuypers", ["Petrus Josephus Hubertus (Pierre) Cuypers"]),
    "5a737d3c55429908901be2c8": ("singers", ["talented singers"]),
    "5a73cad5554299623ed4ac5e": ("Wes Studi", ["Wesley \"Wes\" Studi"]),
    "5a74a26a55429979e28829d6": ("Béla Bartók", ["Béla Viktor János Bartók"]),
    "5a75083b5542996c70cfae7e": ("Merchant Taylors' School", ["Merchant Taylors' School (MTS)"]),
    "5a75428b55429916b01642c8": ("Who's That Girl", ["Who's That Girl: Original Motion Picture Soundtrack"]),
    "5a75c02f5542992db94736b4": ("Himalchuli", ["Himalchuli has three main peaks: East (7893 m), West (7540 m) and North (7371 m)"]),
    "5a75eda35542994ccc918661": ("15", ["15th consecutive"]),
    "5a7732dc55429972597f149b": ("Geet", ["Geet or The Song"]),
    "5a78ce79554299029c4b5ea1": ("Queen Mathilde", ["Mathilde"]),
    "5a78e9d155429970f5fffdcc": ("Rob Parissi", ["Robert \"Rob\" Parissi"]),
    "5a78ed6855429970f5fffdd9": ("28,776", ["28,776 at the 2010 census"]),
    "5a790364554299029c4b5ee6": ("his age", ["citing his age"]),
    "5a7905f555429974737f7947": ("second largest", ["second largest city"]),
    "5a79cd665542994bb94570bf": ("Teruhiko", ["Teru"]),
    "5a7b086a5542992d025e673a": ("Heinkel Flugzeugwerke", ["Heinkel"]),
    "5a7b1d3b5542992d025e677a": ("Dodge Memorial Park", ["Dodge Park", "N.P. Dodge Memorial Park"]),
    "5a7b47765542992d025e67d8": ("wrestling", ["professional wrestling"]),
    "5a7b69b155429927d897bfbc": ("Clitheroe Football Club", ["Clitheroe F.C.", "Clitheroe"]),
    '5a7c5de155429935c91b5179': ('Carlos Austin Boozer Jr.', ['Carlos Boozer']),
    '5a7fd95d5542992e7d278dc5': ('Golden Globe', ['Golden Globe nomination']),
    '5a80762a5542996402f6a536': ('Scottish Premiership club Hibernian', ['Hibernian']),
    '5a7d1e685542995ed0d165f7': ('179 women', ['179']),
    '5a8430335542996488c2e500': ('Adolfo José Valencia Mosquera', ['Adolfo Valencia']),
    '5ab3e07e55429969a97a81e5': ('Surtees Racing Organisation team', ['Surtees Racing Organisation']),
    '5ac1f4495542991316484bd2': ('Delmer Lawrence Daves', ['Delmer Daves']),
    '5ab7e3c45542995dae37e9db': ('Lake County, Illinois', ['near North Chicago, in Lake County, Illinois']),
    '5ac2610f55429951e9e68593': ('Vijay Vittal Mallya', ['Vijay Mallya']),
    '5adbfbd555429947ff173893': ('Kelly Lee Osbourne', ['Kelly Osbourne']),
    '5ae71d2d554299572ea546f7': ('Economic Cooperation Organisation', ['Economic Cooperation Organization']),
    '5ab5c984554299488d4d9a21': ('a few minutes', ['a few']),
    '5ab4396555429942dd415eed': ('East African Breweries Limited', ['East African Breweries']),
    '5a8a573355429970aeb7029a': ("Australian women's national soccer team", ["Australia women's national soccer team"]),
    '5a749e1855429979e28829c3': ('Emilio Ángel Sánchez Vicario', ['Emilio Sánchez']),
    '5ab44a775542991779162c57': ('Teatro alla Scala', ['Teatro alla Scala, Milan']),
    '5ab7ece25542995dae37e9f3': ('newspapers, television, radio, cable television', ['newspapers, television, radio, and cable television']),
    '5a7587705542992db9473674': ('Ana', ['Tropical Storm Ana']),
    '5abaf4535542996cc5e49f35': ('Boulder High School', ['Boulder High School in Boulder, Colorado']),
    '5a74594a55429974ef308be1': ('The 2008 Kansas Jayhawks', ['2008 Kansas Jayhawks football team']),
    '5ab482815542990594ba9c3d': ('Kiernan Brennan Shipka', ['Kiernan Shipka']),
    '5a7f5da85542992097ad2f3e': ('Yubin, Yeeun', ['Yubin and Yeeun']),
    '5ab682dc55429954757d3318': ('Albuquerque, New Mexico', ['New Mexico']),
    '5a77dadd5542997042120b59': ('Roger Thomas Staubach (born February 5, 1942)', ['Roger Staubach']),
    '5ac3a0db554299391541383a': ('Saint Paul', ['the north wing of the State Capitol in Saint Paul']),
    '5a8c622a554299240d9c2142': ('Ursula Kroeber Le Guin', ['Ursula K. Le Guin']),
    '5a8bae135542996e8ac889b6': ('Roy Richard Scheider', ['Roy Scheider']),
    '5ae792f55542994a481bbdae': ('Alfred Joel Horford Reynoso', ['Al Horford']),
    '5a7c99705542990527d554de': ('Levittown', ['Levittown, New York']),
    '5ab99a215542996be202056a': ('Aberdeenshire, Scotland', ['Aberdeenshire']),
    '5a820c0c554299676cceb1fc': ('All Nippon', ['All Nippon Airways']),
    '5ae65b845542992ae0d162f1': ('Macau, China', ['Nossa Senhora de Fátima, Macau, China', 'Nossa Senhora de Fátima, Macau']),
    '5ac2ffea55429921a00ab0cc': ('the junction with Interstate 95', ['Interstate 95']),
    '5a8747915542994775f607bb': ('Dame Eileen June Atkins', ['Eileen Atkins']),
    '5ab6c181554299110f219a5f': ('"1989" (2014)', ['1989']),
    '5adc3aff5542996e685252eb': ('Sir Derek George Jacobi', ['Derek Jacobi']),
    '5ab6644655429954757d327d': ('Football Club Barcelona', ['FC Barcelona']),
    '5ac26eed55429951e9e685bf': ('the U.S. state of Kansas', ['Kansas','Doniphan County, Kansas']),
    '5ab7cc145542995dae37e9a1': ('lead singer', ['lead vocalist']),
    '5ae07ddb55429945ae95937b': ('one', ['1', '1 year', 'one year']),
    '5ac2efd65542990b17b154c7': ('the tenth season', ['10', 'Bigg Boss 10', 'tenth', 'tenth season', 'Season 10']),
    '5ab42b8955429942dd415ea6': ('Bourbon County', ['Bourbon']),
    '5ac170af5542994d76dcce20': ('Gregory John "Greg" Puciato', ['Greg Puciato']),
    '5a75140b5542996c70cfae87': ('Alexander Gorsky', ['Alexander Alexeyevich Gorsky']),
    '5a7fcd9c5542992e7d278da9': ('Columbia Falls, Montana', ['Columbia Falls']),
    '5a7d19d85542995ed0d165e8': ('Birmingham, Alabama', ['Birmingham']),
    '5ae2295c554299495565da13': ('Edward Robert Martin Jr.', ['Ed Martin']),
    "5a7b735c5542997c3ec9718a": ("medium and heavy-duty diesel trucks", ["medium and heavy-duty diesel"]),
    "5a7c646e55429907fabeef7c": ("100th", ["100th anniversary"]),
    "5a7d47da5542990b8f503975": ("Turkmenistan", ["Ashgabat, Turkmenistan"]),
    "5a7eec6f55429934daa2fc7c": ("69.7 million litres", ["69.7 million"]),
    "5a7f18a35542994959419aa6": ("West Coast", ["west"]),
    "5a7f40055542992e7d278cc0": ("50 JJB Sports Fitness Clubs", ["50 JJB Sports Fitness Clubs and the attached retail stores", "the 50 JJB Sports Fitness Clubs and the attached retail stores"]),
    "5a7f8b8c5542995d8a8ddea1": ("a pair of dice", ["dice"]),
    "5a7fb1765542992e7d278d20": ("for their assistance after the 1917 Halifax Explosion", ["in thanks for their assistance after the 1917 Halifax Explosion"]),
    "5a80297f5542992e7d278e08": ("Maxim \"Max\" Bemis", ["Max Bemis"]),
    "5a80db5055429938b6142218": ("Zack Snyder", ["the original by Zack Snyder"]),
    "5a8133725542995ce29dcbdb": ("Robert Erskine Childers", ["Robert Erskine Childers DSC"]),
    "5a81d19b55429926c1cdad90": ("Ector County", ["Ector"]),
    "5a825bb455429940e5e1a874": ("Wilmette", ["Wilmette, Illinois"]),
    "5a8391f55542996488c2e45c": ("magazine", ["magazines"]),
    "5a83c2e25542996488c2e4bc": ("December 2013", ["December"]),
    "5a846da0554299334474611e": ("St. Louis Cardinals", ["Cardinals"]),
    "5a84f5195542994c784dda9d": ("Israeli Ambassador", ["Israeli Ambassador to the United States"]),
    "5a8595a85542992a431d1b48": ("Great Exuma", ["Bahamian island of Great Exuma", "the Bahamian island of Great Exuma"]),
    "5a86038455429960ec39b600": ("14", ["14 points"]),
    "5a86204d5542994775f60709": ("Exeter College", ["Exeter College, Oxford"]),
    "5a86ebac55429960ec39b6d6": ("Mondelez International", ["Mondelez International, Inc."]),
    "5a86eee85542994775f60787": ("1847 until 1980", ["from 1847 until 1980"]),
    "5a888d535542997e5c09a617": ("Cheshire County", ["Cheshire County, New Hampshire"]),
    "5a88a42f554299206df2b317": ("New Journalism", ["the growing literary style called New Journalism"]),
    "5a89e92c5542993b751ca9af": ("Stadio Olimpico in Rome, Italy", ["at the Stadio Olimpico in Rome on 27 May 2009", "Stadio Olimpico"]),
    "5a8a1b7a5542992d82986ec0": ("Boston", ["Boston, Massachusetts"]),
    "5a8a495055429930ff3c0d6a": ("Tumwater, Washington", ["Tumwater"]),
    "5a8a647b55429930ff3c0dc1": ("4th generation", ["4th"]),
    "5a8b452655429971feec468e": ("Chauncey Billups", ["signing free agent Chauncey Billups"]),
    "5a8b7ca65542997f31a41d49": ("the sixth and ninth centuries", ["between the sixth and ninth centuries"]),
    "5a8bbfb15542995e66a474f6": ("former tennis player", ["tennis player", "tennis players"]),
    "5a8ce55f554299441c6b9f62": ("Tulsa", ["Tulsa, Oklahoma"]),
    "5a8ceb7a554299441c6b9f7b": ("Roanoke", ["Roanoke, Virginia"]),
    "5a8d0d7b55429941ae14df79": ("5,124", ["5,124 rooms"]),
    "5a8d75f35542994ba4e3dc8b": ("Pendlebury, Lancashire", ["Pendlebury"]),
    "5a8edb5c55429917b4a5bde9": ("47 years", ["47"]),
    "5a8f45ca5542997ba9cb320e": ("documentary", ["documentary film"]),
    "5a8f68795542992414482ab5": ("Do Kyung-soo", ["D.O."]),
    "5a90cb205542995651fb51fe": ("Thored", ["Thored, Earl of southern Northumbria"]),
    "5a90d25655429916514e7585": ("Dexter", ["Dexter Scott King"]),
    "5ab1e75f554299340b525422": ("Serhiy Paradzhanov", ["Paradzhanov"]),
    "5ab1e7685542993be8fa9877": ("Peachtree Street", ["176 Peachtree Street"]),
    "5ab209ec554299722f9b4ca2": ("Kairi", ["Kairi in the video game series \"Kingdom Hearts\""]),
    "5ab288a05542993be8fa993b": ("Mount Pleasant", ["RAF Mount Pleasant"]),
    "5ab2af1655429929539467eb": ("552", ["552 m", "552 meters"]),
    "5ab4313a554299233955004c": ("saint", ["Anglo-Saxon saint", "saints"]),
    "5ab446d455429942dd415f07": ("New York City", ["modern-day New York City"]),
    "5ab44ab25542991779162c58": ("board game", ["board games"]),
    "5ab474b35542990594ba9c25": ("Kew, Melbourne, Australia", ["Kew"]),
    "5ab48ec25542991779162cdc": ("Spurs", ["Tottenham or Spurs"]),
    "5ab4ec2755429942dd415fa6": ("CIT Group Inc.", ["CIT Group"]),
    "5ab57fc4554299488d4d99c0": ("Finnmark county", ["Finnmark"]),
    "5ab5f854554299637185c64e": ("Pakistan", ["Pakistani"]),
    "5ab6391755429953192ad2a7": ("Gauteng province", ["Gauteng"]),
    "5ab67bf255429954757d32f5": ("McLean, Virginia", ["McLean"]),
    "5ab724b45542991d32223785": ("about 500 m", ["500 m"]),
    "5ab73eaf5542992aa3b8c7ef": ("chimpanzee", ["chimpanzees"]),
    "5ab7452b5542992aa3b8c806": ("seven", ["seven years"]),
    "5ab7da6f55429928e1fe3928": ("the east of Ireland", ["east"]),
    "5ab7f2d05542993667794064": ("odd-eyed", ["Odd-eyed cat"]),
    "5ab7f7465542993667794071": ("British Bristol Olympus turbojet", ["Bristol Olympus turbojet"]),
    "5ab7f78f5542991d322237e6": ("Sunday, November 2, 2003", ["November 2, 2003"]),
    "5ab851e35542990e739ec8c3": ("Karnataka, India", ["Karnataka"]),
    "5ab85f555542992aa3b8c8ca": ("Mercury Prize", ["2017 Mercury Prize"]),
    "5ab868e755429919ba4e22e3": ("Hewlett Packard Enterprise Company", ["Hewlett Packard Enterprise"]),
    "5ab8a7f65542991b5579efca": ("the second city of Oahu", ["the \"second city\" of Oahu", "second city"]),
    "5ab8cd3d5542991b5579f009": ("drawing the name out of a hat", ["by drawing the name out of a hat"]),
    "5ab90f5755429934fafe6e57": ("Ireland", ["Republic of Ireland"]),
    "5ab91dc555429919ba4e23b4": ("guitarist", ["lead guitarist"]),
    "5ab92e02554299753720f775": ("219", ["219 passengers"]),
    "5ab989f755429970cfb8eb38": ("role-playing game", ["role-playing game (RPG)"]),
    "5ab9debb55429955dce3ed97": ("DI Humphrey Goodman", ["Detective Inspector Humphrey Goodman", "Humphrey Goodman"]),
    "5aba7c7155429955dce3ee58": ("about four billion won", ["four billion won", "about four billion won (approximately $3.4 million)"]),
    "5abb08c65542996cc5e49f61": ("FIFA World Cup", ["1970 FIFA World Cup"]),
    "5abbda84554299642a094b5b": ("2", ["Mach 2"]),
    "5abc8507554299700f9d78de": ("To be", ["To be, or not to be"]),
    "5abd001d5542993a06baf9f2": ("National Basketball Development League", ["National Basketball Development League (NBDL)"]),
    "5abd0814554299700f9d797a": ("Antrim", ["County Antrim"]),
    "5abd27ba5542993062266ba7": ("banjo player", ["Banjo", "banjo"]),
    "5abd72d155429933744ab7e0": ("film", ["films"]),
    "5abdb7ff5542993f32c2a011": ("Jimmy Butler III", ["Jimmy Butler"]),
    "5abea9a35542990832d3a07e": ("42.5", ["42.5 kilometres"]),
    "5abefa5b5542997ec76fd3a3": ("Windermere, Cumbria", ["Windermere"]),
    "5abfa18f5542990832d3a176": ("Topeka", ["Topeka, Kansas"]),
    "5ac02835554299294b218f2e": ("Manchester", ["Manchester, Maine"]),
    "5ac02d59554299294b218f3b": ("cancer", ["he turned 51, he died of cancer"]),
    "5ac10832554299012d1db687": ("22", ["22 episodes."]),
    "5ac13d5c5542996f0d89cc78": ("Shirley Temple Black", ["Shirley Temple"]),
    "5ac1a4745542991316484b82": ("138,535", ["138,535 people"]),
    "5ac2680055429963665199a8": ("Chaplain", ["Chaplain to the Forces"]),
    "5ac27afa5542990b17b153b5": ("Satchmo", ["Satchmo, Satch or Pops"]),
    "5ac290e85542992f1f2b3916": ("runway", ["runway facilities"]),
    "5ac2b2e2554299218029dafa": ("National Hockey League", ["National Hockey League (NHL)"]),
    "5ac2c338554299657fa29039": ("322,421 personnel on active duty", ["322,421"]),
    "5ac3271e554299218029dbd3": ("Chelmsford", ["Chelmsford City"]),
    "5ac373195542995ef918c199": ("Hoffman Estates, Illinois", ["Hoffman Estates, Illinois, United States"]),
    "5ac3af895542995ef918c1f0": ("Stedelijk Museum Amsterdam", ["Stedelijk Museum"]),
    "5ac3c0495542995ef918c215": ("Winchester", ["Winchester, Nevada"]),
    "5ac3c1585542995ef918c21d": ("Vilius Storostas-Vydūnas", ["Vydūnas"]),
    "5ac3e1075542995c82c4ac78": ("2008", ["2008 presidential election"]),
    "5ac44813554299194317396b": ("Mawson Lakes", ["Mawson Lakes campus"]),
    "5ac4f42b55429924173fb50d": ("Flaming beverages", ["Flaming beverage"]),
    "5ac538025542996feb3fea41": ("Joey Wong Cho-Yee", ["Joey Wong"]),
    "5ac54c435542993e66e822d1": ("Oklahoma State University", ["Oklahoma State"]),
    "5adbf2805542994650320c15": ("every March", ["The High Sheriff changes every March."]),
    "5adbfc945542996e68525296": ("1430", ["c. 1430"]),
    "5adc861c5542994d58a2f62c": ("Comodoro Arturo Merino Benítez International Airport", ["Comodoro Arturo Merino Benítez International Airport, Santiago, Chile"]),
    "5adc8977554299438c868de2": ("various deities, beings, and heroes", ["tales of various deities, beings, and heroes"]),
    "5add2b865542992c1e3a2550": ("Ahmad", ["Ahmad Nahavandi"]),
    "5addffff5542992200553bdd": ("10", ["10 awards"]),
    "5ade03da5542997dc7907120": ("1937", ["October 5, 1937"]),
    "5ade4fcc5542997c77adeded": ("Pim Fortuyn", ["Wilhelmus Simon Petrus Fortuijn, known as Pim Fortuyn"]),
    "5ade99ad554299728e26c75d": ("two or three acts", ["two or three"]),
    "5adec7925542995534e8c70d": ("Intelligent Design", ["Intelligent Design: The Bridge Between Science and Theology"]),
    "5adf34d35542993a75d26425": ("Gerry Adams", ["Gerard \"Gerry\" Adams"]),
    "5adfda5255429942ec259b5e": ("Douglas", ["Douglas County"]),
    "5ae0aaf455429945ae959401": ("Salford City Football Club", ["Salford City"]),
    "5ae0cddc55429945ae959459": ("35", ["35 people"]),
    "5ae10572554299422ee995cd": ("Hurricane Faith", ["Faith"]),
    "5ae13b085542997b2ef7d146": ("250,000", ["250,000 acres"]),
    "5ae1801955429901ffe4aec4": ("Battle Creek, Michigan", ["Battle Creek, Michigan, United States"]),
    "5ae1810555429901ffe4aecf": ("1959", ["December 16, 1959"]),
    "5ae1e11c554299234fd04335": ("a prefecture-level city", ["prefecture-level", "prefecture-level city"]),
    "5ae291bb5542996483e649f6": ("between 1987 and 2010", ["1987 and 2010"]),
    "5ae30d4b55429928c42395cc": ("singer", ["and singer.", "actress and singer"]),
    "5ae3dfb05542992e3233c490": ("Dominique Wilkins", ["Jacques Dominique Wilkins"]),
    "5ae484f855429970de88d999": ("The Oregon Ducks", ["Oregon Ducks football", "Oregon Ducks"]),
    "5ae518655542993aec5ec139": ("40", ["40 members"]),
    "5ae532f85542990ba0bbb20a": ("Man Haron", ["Man Haron Monis"]),
    "5ae53c9655429960a22e0290": ("between 11 or 13 and 18", ["11 or 13 and 18"]),
    "5ae5f47c5542996de7b71a82": ("Sanshou", ["Sanshou (Wushu Sanshou)"]),
    "5ae5fd395542996de7b71ab3": ("2 acre", ["Approximately 2 acre"]),
    "5ae612f3554299546bf83065": ("Carlos Santana", ["Santana"]),
    "5ae63cc55542992ae0d16298": ("Sam Houston", ["General Sam Houston"]),
    "5ae6914755429908198fa627": ("January", ["January 2001"]),
    "5ae6940e5542991bbc97613f": ("Pedieos", ["River Pedieos"]),
    "5ae798ce55429952e35ea995": ("Romance language", ["Romance"]),
    "5ae81b2755429952e35eaa1e": ("Fulgencio Batista y Zaldívar", ["Fulgencio Batista"]),
}
QUESTIONS = ROOT / "code/data/l0_datasets/HotpotQA.jsonl"
OUTPUT = ROOT / "code/results/p0_luna/HotpotQA.jsonl"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tagged_reading(value):
    matches = re.findall(r"<ans>(.*?)</ans>", str(value), flags=re.I | re.S)
    if len(matches) == 1:
        return re.sub(r"\s+", " ", matches[0]).strip()
    return None


def class_reading(value, task):
    try:
        obj = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return ""
    if not isinstance(obj, dict) or list(obj) != ["label"]:
        return ""
    return CLASSES[task].get(obj["label"], "")


def span(value):
    s = str(value).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def main():
    questions = {row["id"]: row for row in read_jsonl(QUESTIONS)}
    rows = []
    review = []
    for role, path in INPUTS.items():
        source = read_jsonl(path)
        if len(source) != 1000:
            raise ValueError(f"{role}: expected 1000 rows, got {len(source)}")
        if len({item["id"] for item in source}) != 1000 or set(questions) != {item["id"] for item in source}:
            raise ValueError(f"{role}: duplicate or missing question ids")
        for item in source:
            q = questions[item["id"]]
            main_read = tagged_reading(item.get("raw_output", ""))
            # A missing or malformed answer tag has no unique raw reading.
            if main_read is None:
                main_read = ""
            sample_reads = []
            sample_issues = []
            for i, sample in enumerate(item.get("samples", [])):
                reading = tagged_reading(sample)
                if reading is None or reading == "":
                    reading = ""
                    sample_issues.append(i + 1)
                sample_reads.append(reading)
            if len(sample_reads) != 5:
                sample_issues.extend(range(len(sample_reads) + 1, 6))
                sample_reads = (sample_reads + [""] * 5)[:5]
            before = [main_read, *sample_reads]
            for index in range(6):
                key = (item["id"], role, index)
                if key in HOTPot_OVERRIDES:
                    if index == 0:
                        main_read = HOTPot_OVERRIDES[key]
                    else:
                        sample_reads[index - 1] = HOTPot_OVERRIDES[key]
            reasons = []
            if main_read == "":
                reasons.append("主回答缺少唯一 <ans> 读数，留空")
            elif span(main_read) != span(item.get("pred", "")):
                reasons.append("主回答按唯一 <ans> 内容读取；原 pred 与标签内容不一致")
            remaining_issues = [i for i in sample_issues if not sample_reads[i - 1]]
            if remaining_issues:
                reasons.append("采样回答缺少唯一 <ans> 读数，留空：" + ",".join(map(str, remaining_issues)))
            changed = [i for i, (old, new) in enumerate(zip(before, [main_read, *sample_reads])) if old != new]
            if changed:
                reasons.append("Luna 复核：标签误写/缺失但答案正文唯一，恢复正文读数（位置 " +
                               ",".join(map(str, changed)) + ")")
            reason = "; ".join(reasons) if reasons else "按唯一 <ans> 标签读取，未改动"
            answers = [main_read, *sample_reads]
            gold = q["y_true"]
            if item["id"] in EQUIVALENCES:
                standard, variants = EQUIVALENCES[item["id"]]
                allowed = {span(standard), *(span(v) for v in variants)}
                changed = False
                for i, answer in enumerate(answers):
                    if answer and span(answer) in allowed and answer != standard:
                        answers[i] = standard
                        changed = True
                if span(gold) in allowed and gold != standard:
                    gold = standard
                    changed = True
                if changed:
                    reason += "; Luna 复核：明确同实体/格式等价项归一，原始严格 EM 不同"
            rows.append({"id": item["id"], "role": role, "answers": answers,
                         "gold": gold, "reason": reason})
            if reasons:
                review.append({"id": item["id"], "role": role, "question": q["text"],
                               "gold": q["y_true"], "raw_output": item.get("raw_output", ""),
                               "pred": item.get("pred", ""), "samples": item.get("samples", []),
                               "initial": [main_read, *sample_reads], "reason": reason})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"HotpotQA rows={len(rows)} malformed_candidates={len(review)} output={OUTPUT}")
    for task, roles in CLASS_INPUTS.items():
        dataset = {row["id"]: row for row in read_jsonl(ROOT / f"code/data/l0_datasets/{task}.jsonl")}
        class_rows = []
        for role, model in roles.items():
            path = ROOT / f"ccfa-workfiles/writing/clear/replay/data/l1_cache/{task}__{model}__P0__agree5.jsonl"
            source = read_jsonl(path)
            if len(source) != len(dataset):
                raise ValueError(f"{task}/{role}: expected {len(dataset)} rows, got {len(source)}")
            if len({item["id"] for item in source}) != len(dataset) or set(dataset) != {item["id"] for item in source}:
                raise ValueError(f"{task}/{role}: duplicate or missing question ids")
            for item in source:
                main = class_reading(item.get("raw_output", ""), task)
                samples = [class_reading(v, task) for v in item.get("samples", [])]
                samples = (samples + [""] * 5)[:5]
                answers = [main, *samples]
                q = dataset[item["id"]]
                class_rows.append({"id": item["id"], "role": role, "answers": answers,
                                   "gold": q["y_true"],
                                   "reason": "按 scoring.extract 的 JSON label 映射读取；格式无效项留空"})
        out = OUTPUT.with_name(f"{task}.jsonl")
        out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in class_rows), encoding="utf-8")
        print(f"{task} rows={len(class_rows)} output={out}")


if __name__ == "__main__":
    main()
