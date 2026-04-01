
from flask import Flask, render_template, request
import xmodel
from xmodel import get_headlines

app=Flask(__name__)

# working home route

# @app.route('/',methods=['GET', 'POST'])
# def home():
#   if request.method == 'POST':
#     url = request.form['url']
#     predict = xmodel.predict(url)
#     value = predict[1]
#     summary = predict[2]
#     article_title = predict[0]
#     image=predict[3]
#     return render_template('result.html',
#                           value = value,
#                           summary = summary,
#                           article_title=article_title,
#                           url=url,
#                           image=image)
#   else:
#     return render_template('home.html')






# @app.route('/', methods=['GET', 'POST'])
# def home():
#     if request.method == 'POST':
#         url = request.form['url']
#         predict = xmodel.predict(url)

#         article_title = predict[0]
#         value = predict[1]         # verdict
#         summary = predict[2]
#         image = predict[3]
#         top_words = predict[4]     # new: influential words

#         return render_template(
#             'result.html',
#             value=value,
#             summary=summary,
#             article_title=article_title,
#             url=url,
#             image=image,
#             top_words=top_words     # pass to template
#         )
#     else:
#         return render_template('home.html')

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        url = request.form['url']
        predict = xmodel.predict(url)
        article_title, value, summary, image, top_words, confidence, lime_words = predict

        return render_template('result.html',
                               value=value,
                               summary=summary,
                               article_title=article_title,
                               url=url,
                               image=image,
                               top_words=top_words,
                               confidence=confidence,
                               lime_words=lime_words)
    else:
        return render_template('home.html')



@app.route('/newsfeed')
def news_feed():
    headlines=get_headlines()
    return render_template('news_feed.html',headlines=headlines)

@app.route('/aboutus')
def about_us():
    return render_template('about_us.html')



if __name__=='__main__':
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False, threaded=True)
