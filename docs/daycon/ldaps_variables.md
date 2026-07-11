# LDAPS 변수 수집 메모

출처: `docs/daycon/nwp_grib_guidance.pdf` 25~29쪽, "국지예보모델(UM 1.5km L70) 외부제공 목록".

## API 기준

- APIHub 항목: `1.1.1 UM모델 다운로드`
- 엔드포인트: `https://apihub.kma.go.kr/api/typ06/url/nwp_vars_down.php`
- LDAPS 모델 코드: `nwp=l015`
- CSV 저장: `dataType=TEXT`
- 변수는 한 요청에 하나씩 받아 파일을 분리 저장한다.

## 풍력 예측용 권장 세트

### `wind_surface`

단일면/토양면(`sub=unis`)에서 풍력 예측에 먼저 쓸 변수만 받는 세트다.

```text
ugrd,vgrd,50un,50vn,50ux,50vx,maxg,tmpr,rhwt,spfh,prms,pres,hpbl,ncpc,lspr,lcdc,mcdc,hcdc,tcar,tcam
```

포함 의도:

- 바람: `ugrd`, `vgrd`, `50un`, `50vn`, `50ux`, `50vx`, `maxg`
- 공기밀도/기상상태: `tmpr`, `rhwt`, `spfh`, `prms`, `pres`
- 경계층: `hpbl`
- 강수/구름: `ncpc`, `lspr`, `lcdc`, `mcdc`, `hcdc`, `tcar`, `tcam`

### `wind_pressure_850`

등압면(`sub=pres`, `pres=850`)에서 중상층 바람과 상태를 받는 세트다.

```text
ugrd,vgrd,tmpr,rhwt,ghgt
```

## 사용 예

```bash
python scripts/fetch_ldaps.py --year 2021 --variable-set wind_surface
python scripts/fetch_ldaps.py --year 2021 --sub pres --pres 850 --vars ugrd,vgrd,tmpr,rhwt,ghgt
python scripts/fetch_ldaps.py --list-variables
```

`.env`에서는 다음처럼 지정할 수 있다.

```env
KMA_LDAPS_VARIABLE_SET=wind_surface
```

직접 지정하려면 preset을 비우고 `KMA_LDAPS_SUB`, `KMA_LDAPS_PRES`, `KMA_LDAPS_VARS`를 설정한다.

```env
KMA_LDAPS_VARIABLE_SET=
KMA_LDAPS_SUB=pres
KMA_LDAPS_PRES=850
KMA_LDAPS_VARS=ugrd,vgrd,tmpr,rhwt,ghgt
```

## 등압면 변수

`sub=pres`에서 받을 수 있는 변수 7종:

| 변수 | 설명 |
|---|---|
| `dzdt` | Vertical Velocity (Pressure Level) |
| `ugrd` | U-component of wind |
| `vgrd` | V-component of wind |
| `ghgt` | Geopotential Height (Pressure Level) |
| `tmpr` | Temperature (Pressure Level) |
| `rhic` | RH wrt. Ice ON PLEV |
| `rhwt` | Relative Humidity |

등압면:

```text
1000,975,950,925,900,875,850,800,750,700,650,600,550,500,450,400,350,300,250,200,150,100,70,50
```

## 단일면/토양면 변수

`sub=unis`에서 받을 수 있는 변수 136종:

```text
ndns,swdr,swdf,tdsw,ndnl,oulw,dlws,ncpc,snol,lspr,lssr,hpba,hfso,llri,ugrd,vgrd,hfsf,xblw,yblw,lhtf,tmpr,tmin,tmax,spfh,tomf,rhwt,visi,fogf,dptp,pvis,15tl,15qt,visp,shf1,shf2,shf3,shf4,shf5,shf6,shf7,shf8,shf9,htbm,scst,dscn,dsco,net1,net2,net3,net4,net5,net6,net7,net8,net9,sto1,sto2,sto3,sto4,sto5,sto6,sto7,sto8,sto9,hcn1,hcn2,hcn3,hcn4,hcn5,wcn1,wcn2,wcn3,wcn4,wcn5,15t1,15t2,15t3,15t4,15t5,15t6,15t7,15t8,15t9,15h1,15h2,15h3,15h4,15h5,15h6,15h7,15h8,15h9,hdlb,stc1,stc2,stc3,stc4,stc5,maxg,cblt,snom,smc1,smc2,smc3,smc4,tso1,tso2,tso3,tso4,rofr,srof,vlcd,lcdc,mcdc,hcdc,cb25,cb45,tcar,tcam,cfb1,lcbs,wbfl,tcth,50un,50vn,50ux,50vx,prms,snoa,tmps,hpbl,sfcr,land,fice,dist,pres
```
