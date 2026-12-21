# test_dataset.py
# 架空の社内ツールと規程。文書を読まないと答えられない質問で、RAGの効果を確かめる
test_cases = [
    {
        'id': 'q01',
        'prompt': "StormDBの既定のポート番号とデータ保持期間を教えてください。",
        'expected': {'keywords': ["7419", "37日"]},
        'domain': 'direct'
    },
    {
        'id': 'q02',
        'prompt': "StormDBのバックアップは何世代残りますか。手動で取るコマンドも教えてください。",
        'expected': {'keywords': ["9世代", "stormctl snapshot"]},
        'domain': 'direct'
    },
    {
        'id': 'q03',
        'prompt': "StormDBでSD-212が出ました。原因と、対処に使うコマンドは何ですか。",
        'expected': {'keywords': ["88%", "stormctl prune"]},
        'domain': 'direct'
    },
    {
        'id': 'q04',
        'prompt': "PropelAuthのアクセストークンとリフレッシュトークンの有効期限はそれぞれどれくらいですか。",
        'expected': {'keywords': ["43分", "19日"]},
        'domain': 'direct'
    },
    {
        'id': 'q05',
        'prompt': "ログインに何度も失敗して入れなくなりました。待てば直りますか。急ぎの場合はどこに電話すればよいですか。",
        'expected': {'keywords': ["25分", "5832"]},
        'domain': 'paraphrase'
    },
    {
        'id': 'q06',
        'prompt': "別々の拠点で同時に同じデータを書き換えたら、どの拠点の値が残りますか。それを変える設定項目名も教えてください。",
        'expected': {'keywords': ["大阪", "primary_site"]},
        'domain': 'paraphrase'
    },
    {
        'id': 'q07',
        'prompt': "金曜日に新機能を公開したいのですが、可能ですか。公開できる曜日と、申請先を教えてください。",
        'expected': {'keywords': ["火曜", "木曜", "release-gate"]},
        'domain': 'paraphrase'
    },
    {
        'id': 'q08',
        'prompt': "深刻なトラブルに気づいたら、最初の連絡は何分以内に必要ですか。",
        'expected': {'keywords': ["12分"]},
        'domain': 'paraphrase'
    },
    {
        'id': 'q09',
        'prompt': "勉強用の本を会社のお金で買えますか。上限額と、申請の期限を教えてください。",
        'expected': {'keywords': ["38000", "21日"]},
        'domain': 'paraphrase'
    },
    {
        'id': 'q10',
        'prompt': "HeatSyncの設定ファイル名と、PropelAuthのトークンを更新するコマンドを教えてください。",
        'expected': {'keywords': ["heatsync.toml", "pa-renew"]},
        'domain': 'multi_document'
    },
]

knowledge_base = [
    "StormDBは社内向けの時系列データベースです。既定のポートは7419で、データ保持期間は既定で37日です。保持期間はretention_daysで変更できます。",
    "StormDBのバックアップは毎日午前3時20分に自動実行され、直近9世代が保存されます。手動で取る場合はstormctl snapshotを実行します。",
    "StormDBで書き込みが拒否されエラーコードSD-212が出た場合は、ディスク使用率が88%を超えています。古いパーティションをstormctl pruneで削除してください。",
    "PropelAuthは社内認証基盤です。アクセストークンの有効期限は43分、リフレッシュトークンは19日です。更新にはpa-renewコマンドを使います。",
    "PropelAuthでは、パスワードを6回続けて間違えるとアカウントがロックされます。ロックは25分後に自動解除されます。すぐに解除したい場合は内線5832へ連絡してください。",
    "HeatSyncは拠点間のキャッシュ同期ツールです。同期間隔は既定で17秒、設定ファイルはheatsync.tomlです。",
    "HeatSyncで同じキーが複数拠点で更新された場合は、大阪拠点の値が優先されます。優先拠点はprimary_siteで変更できます。",
    "本番環境へのリリースは火曜日と木曜日のみ可能です。承認者は2名必要で、申請はSlackの#release-gateチャンネルで行います。",
    "夜間当番は毎週水曜日の10時に交代します。重大障害では、検知から12分以内に一次報告を出します。",
    "技術書の購入補助は1人あたり年間38000円までです。申請には領収書が必要で、締め切りは毎月21日です。",
]
