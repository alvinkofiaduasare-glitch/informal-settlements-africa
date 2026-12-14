# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Add slide transitions and click-by-click fade-in builds to shapes named anim<N>_*."""

import re, sys, zipfile, shutil, os

src, dst = sys.argv[1], sys.argv[2]
zin = zipfile.ZipFile(src)
zout = zipfile.ZipFile(dst + ".tmp", "w", zipfile.ZIP_DEFLATED)

DARK_TRANS = '<p:transition spd="slow"><p:push dir="u"/></p:transition>'
FADE_TRANS = '<p:transition spd="med"><p:fade/></p:transition>'


def timing(groups):
    nid = [2]

    def n():
        nid[0] += 1
        return nid[0]

    clicks = []
    for g in sorted(groups):
        ids = groups[g]
        outer, inner = n(), n()
        effs = []
        for k, sp in enumerate(ids):
            e, s1, s2 = n(), n(), n()
            node = "clickEffect" if k == 0 else "withEffect"
            effs.append(
                f'<p:par><p:cTn id="{e}" presetID="10" presetClass="entr" presetSubtype="0" fill="hold" nodeType="{node}">'
                f'<p:stCondLst><p:cond delay="{k * 60}"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{s1}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
                f'<p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
                f'<p:to><p:strVal val="visible"/></p:to></p:set>'
                f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{s2}" dur="500"/><p:tgtEl><p:spTgt spid="{sp}"/></p:tgtEl></p:cBhvr></p:animEffect>'
                f"</p:childTnLst></p:cTn></p:par>"
            )
        clicks.append(
            f'<p:par><p:cTn id="{outer}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>'
            f'<p:par><p:cTn id="{inner}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
            + "".join(effs)
            + "</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>"
        )
    return (
        '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
        '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
        + "".join(clicks)
        + '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
        '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
        "</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>"
    )


# which layouts are dark (section dividers get push transition)
layout_of = {}
for name in zin.namelist():
    m = re.match(r"ppt/slides/_rels/(slide\d+)\.xml\.rels", name)
    if m:
        rel = zin.read(name).decode()
        lm = re.search(r"slideLayouts/(slideLayout\d+)\.xml", rel)
        layout_of[m.group(1)] = lm.group(1) if lm else None
layout_names = {}
for name in zin.namelist():
    m = re.match(r"ppt/slideLayouts/(slideLayout\d+)\.xml$", name)
    if m:
        x = zin.read(name).decode()
        nm = re.search(r'<p:cSld name="([^"]*)"', x)
        layout_names[m.group(1)] = nm.group(1) if nm else ""

for item in zin.infolist():
    data = zin.read(item.filename)
    m = re.match(r"ppt/slides/(slide\d+)\.xml$", item.filename)
    if m:
        x = data.decode()
        groups = {}
        for sid, nm in re.findall(r'<p:cNvPr id="(\d+)" name="anim(\d+)_[^"]*"', x):
            pass
        for mm in re.finditer(r'<p:cNvPr id="(\d+)" name="(anim(\d+)_[^"]*)"', x):
            groups.setdefault(int(mm.group(3)), []).append(mm.group(1))
        lay = layout_names.get(layout_of.get(m.group(1)), "")
        trans = DARK_TRANS if lay == "SECTION_DARK" else FADE_TRANS
        extra = trans + (timing(groups) if groups else "")
        x = x.replace("</p:clrMapOvr></p:sld>", "</p:clrMapOvr>" + extra + "</p:sld>")
        data = x.encode()
        print(item.filename, lay, {k: len(v) for k, v in groups.items()})
    zout.writestr(item, data)
zout.close()
shutil.move(dst + ".tmp", dst)
