"""Summarize every declared result, update manuscript, and optionally render PDFs."""
from pathlib import Path
import argparse,json,math,re,shutil,subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist

P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--baseline',type=Path,default=P.parent/'academic_revision');ap.add_argument('--pdf',action='store_true');args=ap.parse_args()
O=P/'execution';F=P/'figures';F.mkdir(exist_ok=True)
d=pd.read_csv(O/'summary.csv');paired=pd.read_csv(O/'paired_contrasts.csv');report=json.loads((O/'RUN_REPORT.json').read_text());audit=json.loads((O/'AUDIT.json').read_text())
assert audit['audit_passed'] and report['reps']==10000
radius=math.sqrt(2*math.log(2*len(paired)/.05)/report['reps'])
paired['simultaneous_mc_low']=np.maximum(-1,paired.mean_difference-radius);paired['simultaneous_mc_high']=np.minimum(1,paired.mean_difference+radius)
paired.to_csv(O/'paired_contrasts_simultaneous.csv',index=False)
focus=d[(d.case_id==63)&(d.threshold_offset==-.005)]
policies=['split_zero__clopper_pearson','split_unit__clopper_pearson','diversified__clopper_pearson','direct__clopper_pearson']
labels=['Split, zero overhead','Split, unit overhead','Varied exposure','Direct mission']
focus=focus[focus.policy.isin(policies)];focus.to_csv(O/'focus_case.csv',index=False)
stats=[]
for (candidate,comparator),g in paired[(paired.kind=='in_catalog')&(paired.n==100000)].groupby(['candidate','comparator']):
    stats.append(dict(candidate=candidate,comparator=comparator,contrasts=len(g),min_difference=float(g.mean_difference.min()),median_difference=float(g.mean_difference.median()),max_difference=float(g.mean_difference.max()),simultaneous_positive=int((g.simultaneous_mc_low>0).sum()),simultaneous_negative=int((g.simultaneous_mc_high<0).sum())))
pd.DataFrame(stats).to_csv(O/'contrast_overview.csv',index=False)
core=d[(d.kind=='in_catalog')&(d.threshold_offset==0)]
coverage=core.groupby('policy').coverage_rate.agg(['min','max']).reset_index();coverage.to_csv(O/'in_catalog_coverage.csv',index=False)
sim=pd.read_csv(O/'simultaneous_false_support.csv');max_upper=float(sim.simultaneous_false_support_upper.max())
stress=d[(d.kind!='in_catalog')&(d.n==100000)&(d.threshold_offset==-.005)]
stress_summary=stress[stress.policy.isin(policies)].groupby(['kind','policy']).agg(min_coverage=('coverage_rate','min'),max_false_support=('false_support_rate','max'),max_incompatibility=('incompatible_rate','max')).reset_index()
stress_summary.to_csv(O/'stress_overview.csv',index=False)
summary=dict(full_run=report,simultaneous_paired_mc_radius=radius,simultaneous_paired_contrasts=len(paired),in_catalog_simultaneous_false_support_max_upper=max_upper,contrast_overview=stats,focus_case_63=focus[['n','policy','truth','epsilon','correct_rate','correct_mc_low','correct_mc_high']].to_dict('records'),stress_overview=stress_summary.to_dict('records'),scope='Finite prespecified synthetic grid only. No universal design superiority, industrial prevalence, or priority claim.')
(O/'EVIDENCE_SUMMARY.json').write_text(json.dumps(summary,indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
def save(stem):
    plt.savefig(F/(stem+'.pdf'));plt.savefig(F/(stem+'.png'),dpi=180);plt.close()
fig,ax=plt.subplots(figsize=(7.3,3.6))
for policy,label in zip(policies,labels):
    g=focus[focus.policy==policy].sort_values('n');y=100*g.correct_rate
    ax.errorbar(g.n,y,yerr=np.vstack([y-100*g.correct_mc_low,100*g.correct_mc_high-y]),fmt='o-',capsize=3,label=label)
ax.set_xscale('log');ax.set(xlabel='Base batch size n',ylabel='Correct rejection (%)',ylim=(-3,104));ax.legend(frameon=False,fontsize=8.5,ncol=2);fig.tight_layout();save('fig5_sampled_power')
fig,axes=plt.subplots(1,2,figsize=(8.6,3.5),sharey=True)
for ax,comp,title in zip(axes,['split_unit__clopper_pearson','direct__clopper_pearson'],['Against unit-overhead split','Against direct mission']):
    g=paired[(paired.kind=='in_catalog')&(paired.n==100000)&(paired.candidate=='diversified__clopper_pearson')&(paired.comparator==comp)].merge(d[['case_id','beta']].drop_duplicates(),on='case_id')
    for j,beta in enumerate(sorted(g.beta.unique())):
        q=g[g.beta==beta].sort_values(['case_id','threshold_offset']);jitter=np.linspace(-.18,.18,len(q))
        ax.scatter(j+jitter,100*q.mean_difference,s=11,alpha=.6,color='#244d79')
        ax.plot([j-.22,j+.22],[100*q.mean_difference.median()]*2,color='#b35b28',lw=2)
    ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(5),['0.7','1','1.2','2','3']);ax.set(xlabel='Weibull shape',title=title)
axes[0].set_ylabel('Correct-decision difference\n(percentage points)');fig.tight_layout();save('fig6_grid_contrasts')
fig,axes=plt.subplots(2,3,figsize=(10,5.6),sharex=True)
kinds=['omitted_partial_reset','dependent_batches','wrong_component_laws'];titles=['Omitted partial reset','Correlated batch outcomes','Wrong component laws']
for col,(kind,title) in enumerate(zip(kinds,titles)):
    for policy,label in zip(policies,labels):
        q=d[(d.kind==kind)&(d.policy==policy)&(d.threshold_offset==-.005)].groupby('n').agg(cov=('coverage_rate','min'),false=('false_support_rate','max'))
        axes[0,col].semilogx(q.index,100*q['cov'],'o-',label=label);axes[1,col].semilogx(q.index,100*q['false'],'o-')
    axes[0,col].axhline(95,color='black',ls='--',lw=.8);axes[0,col].set(title=title,ylim=(-3,104));axes[1,col].set(xlabel='Base batch size n',ylim=(-2,50))
axes[0,0].set_ylabel('Minimum observed coverage (%)');axes[1,0].set_ylabel('Maximum false support (%)')
handles,legend_labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend_labels,loc='lower center',ncol=4,frameon=False,fontsize=8)
fig.tight_layout(rect=(0,.05,1,1));save('fig7_assumption_stress')
for f in (args.baseline/'figures').glob('*'):shutil.copy2(f,F/f.name)

main=(args.baseline/'manuscript_revised.md').read_text().replace('[10]','[11]')
new_abstract='''Binary screening observations may not identify the mission risk of accepted items when reset effects are uncertain. We construct a reset-specific equivalence family linking an age-retaining Weibull population to a healthy–exponential–rejuvenated-Weibull mixture, classify its bias direction, and show a zero-overhead identification failure inside an expanded catalog. Established optimization and confidence methods quantify the consequences. A frozen finite-grid protocol evaluates 90 in-catalog and 12 assumption-violating worlds at three batch sizes, with 10,000 replications per configuration. Raw counts are retained. In one near-threshold configuration at base size 100,000, Clopper–Pearson inference yields correct-rejection rates of 0.22% for unit-overhead split audits, 85.57% for varied exposure, and 99.81% for direct mission follow-up. Across the grid, varied exposure can also underperform split audits. Dependence or wrong component laws can sharply reduce interval coverage. These results distinguish structural identification, finite-sample precision and model adequacy. They establish conditional behavior on declared mathematical models, not industrial prevalence, universal design superiority, or priority over all related reliability-demonstration work.'''
main=re.sub(r'(?s)(## Abstract\n\n).*?(\n\n\*\*Keywords:)',lambda m:m.group(1)+new_abstract+m.group(2),main,count=1)
priority='A recent public archive [10] describes partial identification and error-controlled reliability demonstration under uncertain failure mechanisms. That broad motivation is therefore not claimed as new. Its accompanying manuscript remains incompletely compared; the proposed distinction is the reset-specific construction.\n\n'
main=main.replace('The contribution is a reset-specific equivalence family,',priority+'The contribution is a reset-specific equivalence family,')
main=re.sub(r'(?s)The program samples aggregate binomial counts.*?(?=\n\n!\[)', 'The retained benchmark uses reproducible aggregate binomial counts in JavaScript binary64. Nine structural checks and comparisons with saved reference summaries test its implementation. Its 315,000 policy evaluations reuse observations across policies and are not independent configurations. Section 6.3 adds a separate Python experiment. Source, seed rules and all reference results are supplied.',main,count=1)
main=re.sub(r'(?s)## A5\. Cross-catalog observational alias.*?(?=\n# Statements and Declarations)', '',main,count=1)
focus_rows=[]
for n in [1000,10000,100000]:
    vals=[float(focus[(focus.n==n)&(focus.policy==p)].correct_rate.iloc[0])*100 for p in policies]
    focus_rows.append('| '+f'{n:,}'+' | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
extension='''## 6.3 Sampled validation and assumption stress

The preceding population-centered calculations are planning illustrations. A separate, locally frozen protocol now samples 90 in-catalog worlds: Weibull shape in {0.7,1,1.2,2,3}, calibration hazard in {0.35,log(2),1.2}, mission-to-screen ratio in {0.5,2}, and three declared mixtures. Twelve stress worlds introduce intermediate reset retention, beta-binomial batch correlation, or wrong component laws. At each of three base sizes, 10,000 replications use ten distinct seed blocks. All integer count arrays are retained. The 3.06 million configuration-replications yield 21.42 million policy-interval evaluations; reused intervals and thresholds are not independent experiments.

Three screening programs use both Hoeffding and simultaneous Clopper–Pearson bands. Direct mission follow-up receives a 95% Clopper–Pearson interval and the same planned exposure-time budget. Thresholds are fixed at true risk minus 0.005, true risk, and true risk plus 0.005 before sampling. They define controlled benchmark difficulties, not engineering acceptance limits.

: Correct-rejection percentages in the declared retained-age configuration; 10,000 replications per entry.

| Base n | Split, zero overhead | Split, unit overhead | Varied exposure | Direct mission |
|---:|---:|---:|---:|---:|
'''+ '\n'.join(focus_rows)+'''

Table 4 uses Clopper–Pearson inference, true risk 11.0677% and threshold 10.5677%. At n=100,000, the varied-exposure proportion has a pointwise Monte Carlo interval [84.87%,86.25%], versus [99.70%,99.89%] for direct follow-up. Hoeffding varied-exposure inference resolves none at that setting: interval conservatism materially affects the comparison.

![Sampled correct-rejection proportions for Table 4, with pointwise 95% binomial Monte Carlo intervals. These are sampled outcomes, unlike Figure 4.](figures/fig5_sampled_power.png){width=90%}

Across 180 in-catalog case–threshold contrasts at n=100,000, varied-exposure Clopper–Pearson inference differs from unit-overhead split inference by -9.10 to +99.90 percentage points. It differs from direct follow-up by -97.56 to +0.06 points. Thus neither diversified screening nor the proposed heuristic is universally superior. A separate bounded-difference calculation gives simultaneous 95% Monte Carlo limits of plus or minus 4.88 points over all 3,672 declared paired contrasts; small apparent advantages must not be promoted as discoveries.

![Paired correct-decision differences over the declared finite grid, two threshold sides and n=100,000. Dots are specified configurations, not draws from an industrial population; bars mark within-grid medians.](figures/fig6_grid_contrasts.png){width=95%}

In-catalog empirical coverage ranges from 94.41% to 100%; the lowest value is a Monte Carlo realization and is not a proof that exact nominal coverage fails. Bonferroni simultaneous Monte Carlo upper limits for all 3,780 in-catalog false-support rows remain below 3.67%. These finite-grid checks do not replace the model-conditional probability argument. Across 1,224 sampled endpoint pairs, independent LP and vertex calculations agree within 6.25e-16.

At n=100,000, varied-exposure Clopper–Pearson coverage falls to 5.50% in a partial-reset stress world and 2.93% under wrong component laws. Under batch correlation, direct-follow-up coverage can fall to 4.93% and false support can reach 44.69%. These failures preserve the distinction between more precise inference and validated assumptions.

![Worst observed coverage and false support across the explicitly specified stress worlds within each category, using Clopper–Pearson inference. The maxima and minima summarize this finite stress grid, not an estimated frequency of industrial failures.](figures/fig7_assumption_stress.png){width=95%}

'''
main=main.replace('# 7. Discussion and conclusion',extension+'# 7. Discussion and conclusion')
main=main.replace('The equivalence-family and expanded-catalog extension was executed in Python in the working environment; its planning bounds are not additional Monte Carlo replications.','The equivalence-family extension and a separate 102-world Monte Carlo experiment were executed in Python. Population-centered planning bounds are distinguished from sampled validation. Raw count arrays and audit records are supplied.')
prior_reference='10. Nafisah IA, Manshi T, Kayid M. Data and computational code for: Limits and benefits of accelerated testing for minimax reliability demonstration under uncertain mixtures of failure mechanisms. *Mendeley Data*. 2026;V1.\n\n<https://doi.org/10.17632/43whfyhkxd.1>\n\n'
main=main.replace('10. Clopper CJ, Pearson ES.',prior_reference+'11. Clopper CJ, Pearson ES.')
start='The construction deliberately calibrates competing laws to the same target-screen survival.'
replacement='Calibrating competing laws to the same target-screen survival proves a failure of uniform inference, not typical industrial nonidentifiability. Richer observations [6] may identify the mixture. Priors can favor one explanation, but identical likelihoods remain indistinguishable from these observations alone. This does not invalidate prior-based decisions.'
main=re.sub(re.escape(start)+r'.*?(?=\n\n)',replacement,main,count=1)
(P/'manuscript_evidence.md').write_text(main)

review='''# Dữ liệu mở rộng, phản biện và mức kết luận có thể bảo vệ

## Kết luận từ đợt bổ sung

Đã tăng bằng chứng thực thi, nhưng dữ liệu mô phỏng không thể tự xác nhận ưu tiên tính mới. Phần mới bổ sung cho phép đánh giá công suất quyết định dưới lấy mẫu, độ nhạy với khoảng tin cậy, giới hạn khi giả định sai và sai số Monte Carlo. Không có dữ liệu controller hay EtherCAT thật.

## 1. Kế hoạch được cố định trước khi xem kết quả

- 90 quần thể trong catalog: 5 Weibull shape, 3 mức hazard hiệu chỉnh, 2 thời lượng mission và 3 hỗn hợp.
- 12 quần thể stress: 3 cơ chế reset trung gian bị bỏ sót, 3 mức tương quan trong batch và 6 sai lệch luật thành phần.
- Ba cỡ mẫu cơ sở: 1.000, 10.000 và 100.000; 10.000 lần lặp mỗi cấu hình, chia 10 khối seed.
- Ba thiết kế kiểm tra, hai cách lập khoảng và đối chứng theo dõi mission trực tiếp; ngân sách thời gian 180n.
- Ngưỡng bằng rủi ro thật cộng {-0,005;0;+0,005}, xác định trước khi lấy mẫu. Đây là độ khó benchmark, không phải chuẩn nghiệm thu công nghiệp.

Protocol đã được đóng băng cục bộ và có SHA256; không gọi là đăng ký nghiên cứu công khai. Có 3,06 triệu lần lặp cấu hình, tạo 21,42 triệu lượt đánh giá phương pháp. Các lượt dùng chung count không phải bằng chứng độc lập. Giữ toàn bộ 102 file NPZ chứa số đếm nguyên, khoảng 42 MB nén, cùng seed, metadata và mã tái tạo.

Ở xác suất 50%, 10.000 lần lặp cho khoảng Monte Carlo điểm khoảng [49,015%;50,985%]. Độ chính xác gần ±0,985 điểm phần trăm này không phải khoảng đồng thời cho mọi so sánh.

## 2. Đối chứng mạnh làm kết luận hẹp hơn

Cấu hình giữ tuổi qua reset có rủi ro 11,0677%, ngưỡng 10,5677%; bảng ghi phần trăm loại đúng quần thể vượt ngưỡng, dùng Clopper–Pearson:

| n cơ sở | Chia phiên, reset không tốn thời gian | Chia phiên, reset tốn 1 đơn vị | Thay đổi thời lượng | Theo dõi mission |
|---:|---:|---:|---:|---:|
'''+ '\n'.join(focus_rows)+'''

Ở n=100.000, khoảng Monte Carlo điểm của phương án thay đổi thời lượng là [84,87%;86,25%]; của theo dõi trực tiếp là [99,70%;99,89%]. Dùng Hoeffding thay cho Clopper–Pearson, phương án thay đổi thời lượng không ra quyết định đúng ở cấu hình hẹp ngưỡng này. Vì vậy không được gộp lợi ích của thiết kế với lợi ích do khoảng tin cậy ít bảo thủ hơn.

Trên 180 tương phản ở n=100.000, lợi thế của phương án thay đổi thời lượng so với chia phiên có overhead nằm trong [-9,10;+99,90] điểm phần trăm, và so với theo dõi mission trong [-97,56;+0,06] điểm. Có trường hợp cải thiện lớn và có trường hợp kém hơn. Không thể bảo vệ tuyên bố tối ưu chung.

Một kiểm tra bổ sung dùng Hoeffding cho chênh lệch chỉ báo bị chặn trong [-1,1], hợp xác suất trên toàn bộ 3.672 tương phản, cho sai số Monte Carlo đồng thời 95% khoảng ±4,88 điểm phần trăm. Đây là kiểm tra độ chính xác của các trung bình mô phỏng, không phải bảo đảm rủi ro vận hành. Các cải thiện rất nhỏ không đủ để gọi là thắng đối chứng.

## 3. Kiểm tra độ tin cậy và kết quả bất lợi

Trong mô hình đúng, cận trên Monte Carlo đồng thời cho mọi hàng chấp nhận nhầm không vượt 3,67%. Điều này chỉ áp dụng trên lưới đã nêu. Bảo đảm toán học vẫn phụ thuộc giả định, không được suy rộng từ tần suất mô phỏng sang mọi mô hình.

Độ phủ thực nghiệm thấp nhất là 94,41% trong 10.000 lần lặp của một cấu hình. Một khoảng Monte Carlo điểm có thể lệch khỏi 95% khi xem nhiều cấu hình; phải xét tính đa bội và lập luận độ phủ chính xác, không kết luận rằng mọi cấu hình đều đã được thực nghiệm xác nhận đạt ít nhất 95%. Đã giữ nguyên giá trị thấp này.

Khi n=100.000:

- Bỏ sót mức giữ tuổi trung gian: độ phủ của thay đổi thời lượng với Clopper–Pearson thấp nhất 5,50%.
- Dùng sai luật thành phần: độ phủ tương ứng có thể chỉ 2,93%.
- Có tương quan trong batch: theo dõi mission trực tiếp cũng có thể chỉ đạt độ phủ 4,93%, và chấp nhận nhầm lên 44,69%.

Thêm mẫu không sửa được sai giả định. Mở rộng catalog cũng không đồng nghĩa đã kiểm định catalog. Khi sai cơ chế hoặc sai độc lập, cần dữ liệu hiệu chỉnh riêng, giới hạn lớp mô hình hợp lý hoặc quy tắc giữ quyết định chưa xác định; chưa có bảo đảm phổ quát cho các tình huống này.

Đã đối chiếu 1.224 cặp cận trên những số đếm được lấy mẫu với một cách giải LP độc lập; sai khác tối đa 6,25e-16. Đã tái tạo nguyên vẹn các mảng số đếm cho 6 case đại diện. Kiểm tra này xác nhận việc thực thi, không xác nhận mô hình vật lý.

## 4. Đối chiếu tính mới phát hiện một tiền lệ gần

Nguồn công khai của Nafisah, Manshi và Kayid, ngày 7/12/2026, DOI 10.17632/43whfyhkxd.1, mô tả kiểm chứng độ tin cậy minimax dưới hỗn hợp cơ chế lỗi chưa chắc chắn. Mô tả đã có partial identification, kiểm tra một/hai mức stress, kiểm soát producer/consumer risk và bất định thời gian. Đây là nguồn tác giả công bố, không phải kết luận của người phản biện rằng hai công trình có cùng định lý.

Trang mô tả và danh mục phụ lục ZIP đã được kiểm tra. Hai thao tác tải phụ lục hết thời gian; chưa đọc được đầy đủ định lý trong bản thảo đi kèm. Vì vậy không nói rằng bài hiện tại đã vượt công trình này hoặc có ưu tiên tuyệt đối. Không suy ra tình trạng bình duyệt của bản thảo chỉ từ một kho dữ liệu.

Phần có thể đề xuất để phân biệt là họ tương đương cụ thể gắn với reset, phân loại hướng sai lệch, và chế độ không nhận dạng trong catalog bốn lớp đúng. Muốn xác nhận ưu tiên của chính kết quả hẹp này, vẫn cần đối chiếu trực tiếp các định lý và lịch sử công bố liên quan. Tăng từ nghìn lên triệu lần chạy không thay được bước đó.

Các nguồn nền khác cho thấy burn-in gắn với an toàn, thiết kế phân biệt mô hình, virtual age và thay đổi thời lượng đều đã có. Burrell, Low Choy và Mengersen (MODSIM 2009) cũng phân biệt độ phù hợp toàn bộ với độ phù hợp ở đuôi phân phối. Do đó không được gọi nhận xét “fit tốt không bảo đảm dự báo rủi ro đúng” là phát hiện mới chung.

Nguồn đối chiếu:

<https://doi.org/10.17632/43whfyhkxd.1>

<https://doi.org/10.1016/j.ress.2024.109942>

<https://itl.nist.gov/div898/handbook/apr/section3/apr312.htm>

<https://mssanz.org.au/modsim09/A6/burrell.pdf>

## 5. Kết luận học thuật sau khi tăng dữ liệu

Đủ bằng chứng hơn để bảo vệ một nghiên cứu tính toán có điều kiện: giới hạn nhận dạng được chứng minh, khả năng sửa thiết kế được lượng hóa bằng dữ liệu lấy mẫu, và các thất bại khi giả định sai được công bố. Chưa đủ để bảo vệ một thuật toán vượt trội phổ quát, mức phổ biến công nghiệp, hoặc ưu tiên tuyệt đối so với công trình gần vừa tìm thấy.

Khuyến nghị giữ đóng góp ở phạm vi reset-specific identifiability và thiết kế quan sát. Bản mở rộng không được quảng bá thành “đã xác nhận tính mới tuyệt đối” hay “chắc được tạp chí rất chọn lọc chấp nhận”. Kết luận này được giữ ngay cả khi số lần chạy đã tăng mạnh.
'''
(P/'Evidence_Review_VI.md').write_text(review)
for src in ['TITLE_PAGE.md','COVER_LETTER.md']:shutil.copy2(args.baseline/src,P/src)
if args.pdf:
    for source,stem in [('manuscript_evidence.md','Mission_Risk_Evidence_Manuscript'),('Evidence_Review_VI.md','Evidence_Review_VI')]:
        for ext in (['pdf','tex','docx'] if source=='manuscript_evidence.md' else ['pdf']):
            cmd=['pandoc',source,'--standalone','-V','geometry:margin=0.85in','-V','mainfont=DejaVu Serif']
            if ext in ['pdf','tex']:cmd+=['--pdf-engine=xelatex']
            subprocess.run(cmd+['-o',stem+'.'+ext],cwd=P,check=True)
print(json.dumps(dict(manuscript_words=len(main.split()),abstract_words=len(new_abstract.split()),figures=main.count('!['),tables=len(re.findall(r'^: ',main,re.M)),simultaneous_paired_mc_radius=radius,max_false_support_simultaneous_upper=max_upper),indent=2))
