from pathlib import Path
import argparse,json,re,shutil,subprocess,hashlib,zipfile
import pymupdf
import pandas as pd
from scipy.stats import beta as beta_dist

P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=P.parent/'mission_risk_evidence');ap.add_argument('--pdf',action='store_true');args=ap.parse_args();S=args.source
TITLE='Limits of mission-risk identification in reset-based acceptance testing'
F=P/'figures';F.mkdir(exist_ok=True)
artwork=[]
for source in sorted((S/'figures').glob('*.pdf')):
    target=F/source.name;shutil.copy2(source,target)
    doc=pymupdf.open(target);pix=doc[0].get_pixmap(dpi=300,alpha=False);pix.set_dpi(300,300);pix.save(target.with_suffix('.png'))
    record={'file':target.name,'vector_drawings':len(doc[0].get_drawings()),'preview_dpi':300}
    if shutil.which('pdftops'):
        subprocess.run(['pdftops','-eps',str(target),str(target.with_suffix('.eps'))],check=True);record['eps']=target.with_suffix('.eps').name
    artwork.append(record)

main=(S/'manuscript_evidence.md').read_text();old_title=main.splitlines()[0][2:];main=main.replace(old_title,TITLE)
table_start=main.index('\n: Focused novelty audit;');table_end=main.index('\n# 2. Observation',table_start);novelty_table=main[table_start:table_end]
main=main[:table_start]+main[table_end:]
main=main.replace('Table 1 separates the ingredients from the restricted contribution.','Supplementary Table S1 separates established tools from the restricted contribution.')
main=re.sub(r'Table ([234])',lambda m:'Table '+str(int(m.group(1))-1),main)
main=main.replace('The strict inequalities are conservative at the boundary; the code adds a 10⁻¹² numerical margin.','The strict inequalities are conservative at the boundary. Decision margins are $10^{-12}$ in the retained JavaScript benchmark and $10^{-10}$ in the Python extension; the latter uses a $10^{-9}$ tolerance when recording numerical coverage.')
main=main.replace('Let w contain the proportions of K latent component classes,','Reset here means a stipulated change in the effective age of a fault mechanism. A software reboot need not rejuvenate physical components. The model assesses whether a proposed observation protocol can support mission-risk extrapolation; it does not validate a controller reset mechanism.\n\nLet w contain the proportions of K latent component classes,')
main=main.replace('This proves the proposition without a numerical search.','This proves the proposition without a numerical search. With positive overhead the fitted mixture can depend on the chosen audit; the proposition does not assert one rival population that matches every audit simultaneously.')
main=main.replace('Three screening programs use both Hoeffding and simultaneous Clopper–Pearson bands.','Three screening programs use both Hoeffding and Clopper–Pearson bands, assigning error $\\alpha/3$ to each of three fixed independent batches. Their simultaneous coverage follows by the same union-bound argument as in Section 3.')
x=pd.read_csv(S/'execution/summary.csv');x=x[(x.kind=='in_catalog')&(x.threshold_offset==0)];J=len(x);r=x.loc[x.coverage_rate.idxmin()];k=int(r.coverage_count);N=int(r.reps)
ci=[float(beta_dist.ppf(.05/(2*J),k,N-k+1)),float(beta_dist.ppf(1-.05/(2*J),k+1,N-k))]
main=main.replace('the lowest value is a Monte Carlo realization and is not a proof that exact nominal coverage fails.','the row attaining the minimum has a Bonferroni simultaneous 95% Monte Carlo interval of [93.39%,95.33%] over 1,890 coverage rows. It includes 95%; these finite-grid intervals do not establish worst-case coverage outside the grid.')
main=main.replace('They establish conditional behavior on declared mathematical models, not industrial prevalence, universal design superiority, or priority over all related reliability-demonstration work.','The conclusions apply to the declared models and observation protocol; industrial prevalence and universal design superiority are not established.')
(P/'JRR_Reviewed_Manuscript.md').write_text(main)

supplement='''# Supplementary notes

## S1. Established ingredients and the restricted claim

The following audit supports the positioning of the manuscript; it is not an exhaustive priority search. The public archive cited as reference 10 overlaps the broad motivation. Its accompanying theorem-level comparison remains open because the source download returned HTTP 403 during this review.
'''+novelty_table.replace(': Focused novelty audit; this is not an exhaustive review.', '**Supplementary Table S1. Established ingredients and their restricted role.**')+'''

## S2. Numerical conventions and Monte Carlo coverage

The retained JavaScript benchmark uses a decision margin of 1e-12. The Python extension uses a decision margin of 1e-10 and a tolerance of 1e-9 when counting coverage. LP-versus-vertex agreement checks concern sampled endpoint pairs, not rigorous interval-arithmetic certificates.

The row with empirical coverage 94.41% has a simultaneous 95% Monte Carlo interval [93.39%,95.33%] after a Bonferroni correction over 1,890 coverage rows. This interval concerns that row's simulated coverage probability; it is not an interval for an industrial reliability parameter.

For each fixed three-audit program, an error allocation alpha/3 per batch gives joint coverage at least 1-alpha under the stated catalog and independence assumptions. Direct mission follow-up uses its own 95% interval conditional on the number of accepted items. Neither construction is an anytime-valid procedure.

## S3. Reproducibility and scope

No numerical data or scientific estimates were changed by this journal-format review. The original 102 count arrays, source, protocol and hashes are retained in the research archive. The companion package contains the evidence runner and audit so that those counts can be regenerated. Use Python 3.12 and the pinned requirements, run run_evidence.py, then audit_evidence.py.

The study is mathematical and computational. It establishes neither a hardware reset law nor the frequency of ambiguous populations in production. Equal planned exposure time does not equalize item-preparation or financial cost.
'''
(P/'JRR_Supplementary_Notes.md').write_text(supplement)
title_page=(S/'TITLE_PAGE.md').read_text().replace(old_title,TITLE)
title_page=title_page.replace('**Corresponding author:** Mai Ngoc Huy','**Corresponding author:** Mai Ngoc Huy\n\n**Institutional mailing address:** WorldQuant University, 609 H Street NE, Suite 335, Washington, DC 20002, USA')
title_page+='\n## Ethical considerations\nThis mathematical and computational study used synthetic data only and involved no human participants, personal data, animals or physical equipment experiments. Consent to participate and consent for publication are not applicable.\n'
(P/'JRR_Title_Page.md').write_text(title_page)
cover=f'''Dear Editor,

Please consider "{TITLE}" as an Original Research Article for the Proceedings of the Institution of Mechanical Engineers, Part O: Journal of Risk and Reliability.

The manuscript studies a specific limit of reset-based acceptance evidence: specified populations can have identical binary screening observations but different post-screen mission risks. It derives an explicit equivalence family and bias direction, then shows when fixed-total-exposure split tests remain nonidentifying inside an expanded catalog. A reproducible synthetic experiment quantifies both useful exposure contrasts and unfavorable comparisons with fixed screening and direct mission follow-up.

The work addresses model uncertainty and reliability-test planning through mathematical analysis and simulation. It does not claim an optimal general audit algorithm, validation on controllers or EtherCAT hardware, or universal superiority. Established optimization and confidence constructions are identified as such. Related uncertainty-aware reliability-demonstration work is cited; no absolute-priority claim is made.

AI assistance in literature retrieval, exposition, code development and drafting is disclosed in the manuscript and title page. Responsibility for the manuscript and its scientific claims rests with the human author. Funding and competing-interest declarations have been confirmed for this study.

Sincerely,

Mai Ngoc Huy

WorldQuant University, Washington, DC 20002, USA

plmaihuy@gmail.com

ORCID: 0009-0001-2812-2689
'''
(P/'JRR_Cover_Letter.md').write_text(cover)
checks=dict(target_journal='Proceedings of the Institution of Mechanical Engineers, Part O: Journal of Risk and Reliability',article_type='Original Research Article',recommended_title=TITLE,main_words_whitespace=len(main.split()),abstract_words=len(main.split('## Abstract')[1].split('**Keywords:')[0].split()),main_figures=main.count('!['),main_tables=len(re.findall(r'^: ',main,re.M)),supplementary_tables=1,artwork=artwork,minimum_coverage_simultaneous_mc_interval=ci,coverage_mc_family_size=J,numerical_data_changed=False,submission_status='HOLD: nearest-work theorem-level comparison remains incomplete; do not label unconditionally ready to submit.',source_download_status='HTTP 403 from the closest archive download in GitHub Actions; metadata is accessible.',portal_note='Author completes final originality/exclusivity attestations and any required personal telephone field in the journal portal. No submission was performed.')
assert checks['main_words_whitespace']<=5000 and 150<=checks['abstract_words']<=200 and checks['main_figures']+checks['main_tables']<=10
(P/'JRR_Readiness_Checks.json').write_text(json.dumps(checks,indent=2))
review='''# Kiểm tra mức sẵn sàng nộp JRR

## Phán quyết

Chọn Journal of Risk and Reliability (Sage, IMechE Part O), dạng Original Research Article. Phạm vi tạp chí cho phép nghiên cứu toán, mô phỏng và tối ưu hóa về rủi ro và độ tin cậy; thiếu dữ liệu controller thật không tự làm bài ngoài phạm vi. Đây là đánh giá độ phù hợp, không phải xác suất được chấp nhận.

Tiêu đề đề nghị: **Limits of mission-risk identification in reset-based acceptance testing**. Tiêu đề cũ dài hơn, đặt trọng tâm hơi quá vào fixed-budget và có thể làm người đọc hiểu sang tối ưu chi phí. Tiêu đề mới bám kết quả chính: giới hạn nhận dạng rủi ro sau nghiệm thu khi cơ chế reset chưa được xác định.

**Chưa khuyến nghị bấm Submit ngay.** Còn một điểm học thuật cần khép lại: đối chiếu kết quả reset-specific với tài liệu gần nhất. Không cần chứng minh tính mới tuyệt đối trên toàn bộ lịch sử khoa học; cần chỉ ra phần đóng góp khác công trình liên quan gần nhất bằng lập luận có căn cứ.

## Những điểm đã sửa được

1. Chuyển bảng nền tảng phương pháp sang Supplementary Table S1. Bài chính còn 7 hình và 3 bảng, phù hợp cách hiểu thận trọng mức thông thường 10 minh họa.
2. Giữ bản thảo dưới 5.000 từ theo phép đếm khoảng trắng, abstract trong khoảng 150–200 từ và sáu keywords.
3. Đồng bộ tiêu đề trong bài, title page và cover letter.
4. Cung cấp artwork vector PDF; tạo preview 300 dpi từ vector gốc. Nếu có pdftops, cung cấp thêm EPS. Preview không phải nội suy ảnh 180 dpi cũ.
5. Phân biệt margin quyết định 1e-12 của benchmark JavaScript với 1e-10 của phần Python, và tolerance 1e-9 khi ghi nhận độ phủ.
6. Nêu rõ chia alpha/3 cho ba batch cố định, khác với alpha/2 của thủ tục hai giai đoạn.
7. Thêm khoảng Monte Carlo đồng thời [93,39%;95,33%] cho hàng có độ phủ thực nghiệm thấp nhất 94,41%, sau hiệu chỉnh trên 1.890 hàng.
8. Nói rõ reset là giả thuyết về effective age; reboot phần mềm không mặc nhiên làm mới tuổi vật lý.
9. Nói rõ hỗn hợp tương đương trong mệnh đề có thể phụ thuộc audit; không khẳng định một cặp quần thể giả lập được mọi audit cùng lúc.
10. Bổ sung công bố AI assistance trong cover letter. Tài trợ và xung đột lợi ích giữ theo xác nhận đã có.

Các sửa này không thay số đếm, kết quả so sánh hoặc dữ liệu nghiên cứu. Dữ liệu thực thi đã kiểm chứng được giữ nguyên.

## Phản biện học thuật khắt khe

| Câu hỏi của người phản biện | Nhận xét |
|---|---|
| Có thuật toán tối ưu mới không? | Không. Charnes–Cooper, Hoeffding, Clopper–Pearson và phép hợp xác suất là nền tảng cũ. |
| Adaptive audit có vượt fixed12 không? | Không có bằng chứng trong benchmark hiện tại. Không được quảng bá như thuật toán tốt hơn. |
| Exposure diversification có luôn tốt hơn không? | Không. Có trường hợp thua lịch cố định và nhiều trường hợp thua direct follow-up. |
| Vậy đóng góp dự kiến nằm ở đâu? | Họ tương đương cụ thể gắn với reset, hướng sai lệch theo Weibull shape và chế độ split-only không nhận dạng trong catalog bốn lớp đúng. |
| Nhiều dữ liệu có làm kết quả đại số mới hơn không? | Không. Dữ liệu hỗ trợ kiểm tra hữu hạn mẫu và độ nhạy; tính mới phải được đối chiếu với công trình trước. |
| Không có controller thật có làm định lý vô hiệu không? | Không. Nó giới hạn tuyên bố về thiết bị thật và mức phổ biến công nghiệp. |
| Mô hình đúng có quá mạnh không? | Có: biết luật thành phần, batch độc lập và chỉ 4 lớp là các giả định hẹp. Các stress failures đã được giữ trong bài. |
| Hạng đầy đủ có đủ để quyết định tốt không? | Không. Hạng và độ chính xác hữu hạn mẫu khác nhau; các thí nghiệm cho thấy khác biệt này. |
| Tăng mẫu có sửa sai dạng mô hình không? | Không. Những trường hợp mất độ phủ nặng đã được báo cáo. |

Theo chuẩn rất chọn lọc, tôi sẽ yêu cầu sửa lớn phần định vị đóng góp trước khi chấp nhận, thay vì yêu cầu chạy thêm hàng triệu lượt mô phỏng giống nhau.

## Điểm còn mở duy nhất về đóng góp

Kho của Nafisah, Manshi và Kayid (Mendeley Data, 7/12/2026, DOI 10.17632/43whfyhkxd.1) là tài liệu liên quan gần. Đã đọc metadata công khai; yêu cầu đọc ZIP công khai bằng runner trả HTTP 403. Không có căn cứ nói rằng các định lý của hai nghiên cứu trùng nhau hoặc đã khác nhau đủ rõ.

Để chuyển sang trạng thái nên nộp, cần một đối chiếu cụ thể: đối tượng quyết định, dữ liệu quan sát, lớp bất định, các định lý tương đương/không nhận dạng và điều kiện thiết kế khôi phục thông tin. Nếu reset-specific family hoặc chế độ không-overhead đã được nguồn đó bao hàm trực tiếp, cần thu hẹp hoặc phát triển đóng góp hơn nữa. Nếu chưa được bao hàm, viết rõ khác biệt đó trong Introduction và cover letter. Không cần một lời hứa ưu tiên tuyệt đối.

## Tạp chí và bước nộp

JRR là lựa chọn đầu tiên phù hợp nhất trong phạm vi hiện tại. Tôi chưa khuyến nghị chọn Reliability Engineering & System Safety làm lần nộp đầu: đóng góp mới và liên hệ kỹ thuật thực chất cần được bảo vệ rõ hơn trước chuẩn phù hợp của tạp chí đó. Đây là phán đoán biên tập, không phải tỷ lệ chấp nhận đã đo.

Trước khi nộp thật, tác giả vẫn hoàn tất khai báo originality/exclusivity, phê duyệt bản cuối và trường liên hệ riêng nếu cổng yêu cầu. Báo cáo này không gửi bài đến tạp chí và không thay thế các xác nhận đó.

Nguồn chính thức đã kiểm tra:

<https://journals.sagepub.com/author-instructions/pio>

<https://www.sagepub.com/shop/subscribe-to-a-journal/proceedings-of-the-institution-of-mechanical-engineers-part-o-journal-of-risk-and-reliability-202028>

<https://www.sciencedirect.com/journal/reliability-engineering-and-system-safety/publish/guide-for-authors>

<https://data.mendeley.com/datasets/43whfyhkxd/1>

<https://www.wqu.edu/contact>
'''
(P/'JRR_Readiness_Review_VI.md').write_text(review)
if args.pdf:
    docs=['JRR_Reviewed_Manuscript','JRR_Title_Page','JRR_Cover_Letter','JRR_Supplementary_Notes','JRR_Readiness_Review_VI']
    for stem in docs:
        for ext in (['pdf','tex','docx'] if stem=='JRR_Reviewed_Manuscript' else ['pdf']):
            cmd=['pandoc',stem+'.md','--standalone','-V','geometry:margin=0.85in','-V','mainfont=DejaVu Serif']
            if ext in ['pdf','tex']:cmd+=['--pdf-engine=xelatex']
            subprocess.run(cmd+['-o',stem+'.'+ext],cwd=P,check=True)
print(json.dumps({k:v for k,v in checks.items() if k!='artwork'},indent=2))
